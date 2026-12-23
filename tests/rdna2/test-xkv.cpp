// 1119 Cross-Layer KV Sharing (xKV) first pure-math slice: sharing plan,
// shared K/V store with per-layer views and the reference attention reader.
// No model, no GPU.
#include "server-xkv.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace server_xkv;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static std::vector<float> make_row(std::mt19937 & rng, size_t dim) {
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> row(dim);
    for (auto & x : row) x = normal(rng);
    return row;
}

static double max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
    double worst = 0.0;
    for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, double(std::fabs(a[i] - b[i])));
    return worst;
}

int main() {
    try {
        // ---- sharing plan validation ----
        plan sharing;
        std::string error;
        CHECK(build_plan(8, { { 0, 1, 2, 3 }, { 4, 5, 6, 7 } }, 2, sharing, &error));
        CHECK(sharing.groups() == 2);
        CHECK(sharing.group_of.size() == 8);
        CHECK(sharing.group_of[3] == 0 && sharing.group_of[7] == 1);
        CHECK(sharing.layers[0] == std::vector<size_t>({ 0, 1, 2, 3 }));
        // Members are ordered even when the group is given unordered.
        plan ordered;
        CHECK(build_plan(4, { { 3, 1 }, { 2, 0 } }, 0, ordered, &error));
        CHECK(ordered.layers[0] == std::vector<size_t>({ 1, 3 }));
        CHECK(ordered.layers[1] == std::vector<size_t>({ 0, 2 }));
        // Every layer is in exactly one group.
        size_t assigned = 0;
        for (const auto & group : sharing.layers) assigned += group.size();
        CHECK(assigned == 8);
        // A single group is valid and shares everything.
        plan single;
        CHECK(build_plan(4, { { 0, 1, 2, 3 } }, 0, single, &error));
        CHECK(single.groups() == 1);

        // Refusals.
        plan refused;
        CHECK(!build_plan(0, { { 0 } }, 0, refused, &error));                  // no layers
        CHECK(!build_plan(4, {}, 0, refused, &error));                         // no groups
        CHECK(!build_plan(4, { { 0, 1 }, { 2 } }, 0, refused, &error));        // layer missing
        CHECK(!build_plan(4, { { 0, 1, 2, 3 }, { 0 } }, 0, refused, &error));  // layer in two groups
        CHECK(!build_plan(4, { { 0, 0, 1 }, { 2, 3 } }, 0, refused, &error));  // duplicate in group
        CHECK(!build_plan(4, { { 0, 1 }, { 2, 4 } }, 0, refused, &error));     // out of range
        CHECK(!build_plan(4, { { 0, 1 }, {}, { 2, 3 } }, 0, refused, &error)); // empty group
        CHECK(!build_plan(4, { { 0, 1 }, { 2, 3 } }, 1, refused, &error));     // too many groups
        CHECK(!error.empty());
        CHECK(build_plan(4, { { 0, 1 }, { 2, 3 } }, 2, refused, &error));      // exactly at the bound

        // Plan determinism.
        plan plan_a, plan_b;
        CHECK(build_plan(8, { { 0, 1, 2, 3 }, { 4, 5, 6, 7 } }, 2, plan_a, &error));
        CHECK(build_plan(8, { { 0, 1, 2, 3 }, { 4, 5, 6, 7 } }, 2, plan_b, &error));
        CHECK(plan_a.group_of == plan_b.group_of && plan_a.layers == plan_b.layers);

        // ---- shared store and per-layer views ----
        const size_t head_dim = 8;
        shared_kv_store store;
        CHECK(store.init(sharing, head_dim, &error));
        CHECK(store.layers() == 8 && store.groups() == 2 && store.head_dim() == head_dim);
        // Members of a group share one buffer; other groups and unknown layers do not.
        CHECK(store.view(0) != nullptr && store.view(0) == store.view(3));
        CHECK(store.view(4) == store.view(7));
        CHECK(store.view(0) != store.view(4));
        CHECK(store.view(8) == nullptr);
        CHECK(store.group_size(0) == 4 && store.group_size(1) == 4);

        std::mt19937 rng(53);
        for (int r = 0; r < 12; ++r) {
            CHECK(store.append(0, make_row(rng, head_dim), make_row(rng, head_dim), &error));
        }
        CHECK(store.group_rows(0) == 12 && store.group_rows(1) == 0);
        CHECK(store.view(2)->size() == 12); // a member sees the group's rows
        CHECK(store.view(5)->empty());
        CHECK(!store.append(2, make_row(rng, head_dim), make_row(rng, head_dim), &error)); // bad group
        CHECK(!store.append(0, std::vector<float>(head_dim - 1, 0.0f),
                std::vector<float>(head_dim, 0.0f), &error)); // bad width

        // Store determinism.
        shared_kv_store store_again;
        CHECK(store_again.init(sharing, head_dim, &error));
        std::mt19937 rng_again(53);
        for (int r = 0; r < 12; ++r) {
            CHECK(store_again.append(0, make_row(rng_again, head_dim), make_row(rng_again, head_dim), &error));
        }
        CHECK(store_again.shared_bytes() == store.shared_bytes());
        CHECK((*store_again.view(1))[3].k == (*store.view(1))[3].k);

        // ---- memory accounting at a realistic layer count ----
        std::vector<std::vector<size_t>> big_groups(8);
        for (size_t g = 0; g < 8; ++g) {
            for (size_t l = 0; l < 4; ++l) big_groups[g].push_back(g * 4 + l);
        }
        plan big;
        CHECK(build_plan(32, big_groups, 0, big, &error));
        shared_kv_store big_store;
        CHECK(big_store.init(big, 128, &error));
        bool wrote = true;
        for (size_t g = 0; g < 8; ++g) {
            for (int r = 0; r < 64; ++r) {
                wrote = wrote && big_store.append(g, make_row(rng, 128), make_row(rng, 128), &error);
            }
        }
        CHECK(wrote);
        // 8 groups x 64 rows x 128 dims x 2 (K,V) x 4 bytes vs the same per layer.
        CHECK(big_store.shared_bytes() == size_t(8) * 64 * 128 * 2 * 4);
        CHECK(big_store.per_layer_bytes() == size_t(32) * 64 * 128 * 2 * 4);
        CHECK(big_store.per_layer_bytes() == 4 * big_store.shared_bytes());
        std::printf("xkv memory: 32 layers -> 8 groups, shared %zu bytes vs per-layer %zu bytes (%.0f%% saved)\n",
                big_store.shared_bytes(), big_store.per_layer_bytes(),
                100.0 * (1.0 - double(big_store.shared_bytes()) / double(big_store.per_layer_bytes())));

        // ---- attention equivalence for identical member layers ----
        const std::vector<float> query = make_row(rng, head_dim);
        std::vector<float> reference, reference_weights;
        {
            std::vector<float> out;
            CHECK(attend(store, 0, query, out, &reference_weights, &error));
            reference = out;
        }
        CHECK(max_abs_diff(reference, attention(*store.view(0), query)) < 1e-7);
        CHECK(reference_weights.size() == 12);
        for (size_t layer = 1; layer < 4; ++layer) {
            std::vector<float> out, layer_weights;
            CHECK(attend(store, layer, query, out, &layer_weights, &error));
            CHECK(out == reference); // every member sees the same shared K/V
            CHECK(layer_weights == reference_weights);
        }
        double weight_sum = 0.0;
        for (const float w : reference_weights) weight_sum += w;
        CHECK(std::abs(weight_sum - 1.0) < 1e-5);

        // A zero query yields the uniform softmax and the mean V row.
        const std::vector<float> zero_query(head_dim, 0.0f);
        std::vector<float> uniform_out, uniform_weights;
        CHECK(attend(store, 2, zero_query, uniform_out, &uniform_weights, &error));
        CHECK(uniform_weights.size() == 12);
        double uniform_dev = 0.0;
        for (const float w : uniform_weights) {
            uniform_dev = std::max(uniform_dev, std::abs(double(w) - 1.0 / 12.0));
        }
        CHECK(uniform_dev < 1e-6);
        double mean_dev = 0.0;
        for (size_t d = 0; d < head_dim; ++d) {
            double mean = 0.0;
            for (int r = 0; r < 12; ++r) mean += (*store.view(2))[r].v[d];
            mean /= 12.0;
            mean_dev = std::max(mean_dev, std::abs(double(uniform_out[d]) - mean));
        }
        CHECK(mean_dev < 1e-6);

        // Reader refusals.
        std::vector<float> refused_out;
        CHECK(!attend(store, 5, query, refused_out, nullptr, &error)); // empty group
        CHECK(!attend(store, 8, query, refused_out, nullptr, &error)); // outside the plan
        CHECK(!attend(store, 0, std::vector<float>(head_dim - 1, 0.0f), refused_out, nullptr, &error));
        shared_kv_store uninitialized;
        CHECK(!attend(uninitialized, 0, query, refused_out, nullptr, &error));

        // ---- bounded deviation when members differ slightly ----
        // The group buffer holds the producer's rows; a member's attention
        // through the shared view stays within the bound of its own dense
        // attention when its K/V differ only by jitter.
        std::mt19937 jitter_rng(71);
        std::normal_distribution<float> jitter(0.0f, 0.01f);
        const size_t members = 4;
        std::vector<kv_row> base(16);
        for (auto & row : base) {
            row.k = make_row(jitter_rng, head_dim);
            row.v = make_row(jitter_rng, head_dim);
        }
        std::vector<std::vector<kv_row>> own(members);
        for (size_t layer = 0; layer < members; ++layer) {
            for (const auto & row : base) {
                kv_row copy = row;
                for (auto & x : copy.k) x += jitter(jitter_rng);
                for (auto & x : copy.v) x += jitter(jitter_rng);
                own[layer].push_back(copy);
            }
        }
        shared_kv_store jittered;
        CHECK(jittered.init(sharing, head_dim, &error));
        wrote = true;
        for (const auto & row : own[0]) wrote = wrote && jittered.append(0, row.k, row.v, &error);
        CHECK(wrote);
        double worst = 0.0;
        for (size_t layer = 0; layer < members; ++layer) {
            std::vector<float> shared_out;
            CHECK(attend(jittered, layer, query, shared_out, nullptr, &error));
            worst = std::max(worst, max_abs_diff(shared_out, attention(own[layer], query)));
        }
        std::printf("xkv shared-vs-own attention max|diff| = %.6f\n", worst);
        CHECK(worst <= 0.05);

        // 1119 - the sharing plan from the cache's shared-layer metadata and
        // from the validated LLAMA_XKV override.
        {
            plan sharing_from_model;
            std::string error;
            // layer 2 reads 0, layer 3 reads 2 (transitive -> one group).
            CHECK(plan_from_shared_layers(4, {-1, -1, 0, 2}, sharing_from_model, &error));
            CHECK(sharing_from_model.groups() == 2);
            CHECK(sharing_from_model.group_of[0] == sharing_from_model.group_of[2] &&
                    sharing_from_model.group_of[2] == sharing_from_model.group_of[3]);
            CHECK(sharing_from_model.group_of[1] != sharing_from_model.group_of[0]);
            CHECK((sharing_from_model.layers[sharing_from_model.group_of[0]] ==
                    std::vector<size_t>({0, 2, 3})));
            // Refusals: out of range, self-share, cycle, wrong metadata size.
            CHECK(!plan_from_shared_layers(4, {-1, -1, -1, 9}, sharing_from_model, &error));
            CHECK(!plan_from_shared_layers(4, {-1, 1, -1, -1}, sharing_from_model, &error));
            CHECK(!plan_from_shared_layers(3, {2, -1, 0}, sharing_from_model, &error));
            CHECK(!plan_from_shared_layers(4, {-1, -1}, sharing_from_model, &error));
            CHECK(!plan_from_shared_layers(0, {}, sharing_from_model, &error));
            // The override: enabled pairs, disabled forms, refusals.
            share_spec spec;
            CHECK(parse_xkv_override("2:0,3:0", spec, &error));
            CHECK(spec.enabled && spec.pairs.size() == 2 && spec.pairs[0] == std::make_pair(2, 0));
            CHECK(parse_xkv_override("off", spec, &error) && !spec.enabled && spec.pairs.empty());
            CHECK(parse_xkv_override("", spec, &error) && !spec.enabled);
            CHECK(!parse_xkv_override("2", spec, &error));
            CHECK(!parse_xkv_override("2:x", spec, &error));
            CHECK(!parse_xkv_override("2:0,2:1", spec, &error));
            CHECK(!parse_xkv_override("-1:0", spec, &error));
            // The live resolver: default-off, metadata-driven, override wins.
            plan sharing_live;
            bool enabled = false;
            CHECK(resolve_share_plan(4, "", {}, sharing_live, enabled, &error));
            CHECK(!enabled && make_share_callback(sharing_live, enabled)(2) == -1);
            CHECK(resolve_share_plan(4, "", {-1, -1, 0, 2}, sharing_live, enabled, &error));
            CHECK(enabled);
            auto callback = make_share_callback(sharing_live, enabled);
            CHECK(callback(2) == 0 && callback(3) == 0); // both read layer 0
            CHECK(callback(0) == -1 && callback(1) == -1); // owner and private
            CHECK(resolve_share_plan(4, "3:1", {-1, -1, 0, 2}, sharing_live, enabled, &error));
            callback = make_share_callback(sharing_live, enabled);
            CHECK(callback(3) == 1); // the override wins over the metadata
            CHECK(!resolve_share_plan(4, "9:0", {}, sharing_live, enabled, &error));
            CHECK(!resolve_share_plan(3, "", {2, -1, 0}, sharing_live, enabled, &error));
        }

        // 1119 - the model-facing resolver the cache constructors install. It
        // is default-off, yields an empty callback when off, and fails closed
        // (no callback, a reason) on an invalid plan; the override wins.
        {
            auto resolved = resolve_model_share_plan(4, {}, "");
            CHECK(!resolved.enabled && !resolved.callback && resolved.error.empty());
            resolved = resolve_model_share_plan(4, {-1, -1, 0, 2}, "");
            CHECK(resolved.enabled && resolved.error.empty());
            CHECK(resolved.callback && resolved.callback(2) == 0 && resolved.callback(3) == 0);
            CHECK(resolved.callback(0) == -1 && resolved.callback(1) == -1);
            resolved = resolve_model_share_plan(4, {-1, -1, 0, 2}, "3:1");
            CHECK(resolved.enabled && resolved.callback(3) == 1); // override wins
            resolved = resolve_model_share_plan(4, {}, "9:0");
            CHECK(!resolved.enabled && !resolved.callback && !resolved.error.empty());
            resolved = resolve_model_share_plan(3, {2, -1, 0}, "");
            CHECK(!resolved.enabled && !resolved.callback && !resolved.error.empty());
        }

        std::printf("PASS xkv checks=%u no_GPU=true\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL xkv checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
