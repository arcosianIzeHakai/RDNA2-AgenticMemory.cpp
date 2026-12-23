// 1118 BeaconKV (reasoning-aware KV eviction) first pure-math slice: policy
// plan over token records and the reference attention reader over kept rows.
// No model, no GPU.
#include "server-beacon-kv.h"

#include "llama-beacon-kv.h" // the FPS selector whose signal the policy fuses

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace server_beacon;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static token_record make_record(int64_t position, bool sink, bool reasoning, double recency, double mass, bool fps = false) {
    token_record record;
    record.position = position;
    record.is_sink = sink;
    record.is_reasoning = reasoning;
    record.recency = recency;
    record.attention_mass = mass;
    record.is_fps_beacon = fps;
    return record;
}

static bool contains(const std::vector<size_t> & v, size_t x) {
    return std::find(v.begin(), v.end(), x) != v.end();
}

static int keep_reason_of(const eviction_plan & plan, size_t record) {
    for (size_t i = 0; i < plan.keep.size(); ++i) {
        if (plan.keep[i] == record) return int(plan.keep_reason[i]);
    }
    return -1;
}

static int evict_reason_of(const eviction_plan & plan, size_t record) {
    for (size_t i = 0; i < plan.evict.size(); ++i) {
        if (plan.evict[i] == record) return int(plan.evict_reason[i]);
    }
    return -1;
}

static double max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
    double worst = 0.0;
    for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, double(std::fabs(a[i] - b[i])));
    return worst;
}

int main() {
    try {
        // ---- sinks and the recent window survive a tight budget ----
        std::vector<token_record> records;
        for (int i = 0; i < 20; ++i) records.push_back(make_record(i, i == 0, false, 0.0, 0.01 * (20 - i)));
        config cfg;
        cfg.budget = 6;
        cfg.recent_window = 3;
        eviction_plan plan;
        std::string error;
        CHECK(plan_eviction(records, cfg, plan, &error));
        CHECK(plan.keep.size() == 6 && plan.evict.size() == 14);
        CHECK(contains(plan.keep, 0)); // the sink
        CHECK(contains(plan.keep, 17) && contains(plan.keep, 18) && contains(plan.keep, 19)); // window
        CHECK(keep_reason_of(plan, 0) == int(keep_reason::sink));
        CHECK(keep_reason_of(plan, 19) == int(keep_reason::recent));
        // Remaining slots go to the highest-mass rows (1 then 2).
        CHECK(contains(plan.keep, 1) && contains(plan.keep, 2));
        CHECK(keep_reason_of(plan, 1) == int(keep_reason::mass));
        CHECK(evict_reason_of(plan, 16) == int(evict_reason::plain_low_mass));
        CHECK(plan.evict_reason.size() == plan.evict.size());
        // The budget is a hard max: sinks take priority in ascending order.
        std::vector<token_record> many_sinks = {
            make_record(0, true, false, 0.0, 0.0),
            make_record(1, true, false, 0.0, 0.0),
            make_record(2, true, false, 0.0, 0.0),
        };
        config tiny;
        tiny.budget = 2;
        tiny.recent_window = 0;
        CHECK(plan_eviction(many_sinks, tiny, plan, &error));
        CHECK(plan.keep.size() == 2 && plan.keep[0] == 0 && plan.keep[1] == 1);

        // ---- reasoning beacons outrank plain tokens of equal recency ----
        std::vector<token_record> tie = {
            make_record(0, true, false, 0.0, 0.0),  // sink
            make_record(1, false, false, 0.0, 0.1),
            make_record(2, false, true, 0.0, 0.5),  // reasoning beacon
            make_record(3, false, false, 0.0, 0.5), // plain, same mass and recency
            make_record(4, false, false, 0.0, 0.1),
            make_record(5, false, false, 1.0, 0.0), // newest -> recent window
        };
        config tie_cfg;
        tie_cfg.budget = 3;
        tie_cfg.recent_window = 1;
        CHECK(plan_eviction(tie, tie_cfg, plan, &error));
        CHECK(plan.keep.size() == 3);
        CHECK(contains(plan.keep, 0) && contains(plan.keep, 5));
        CHECK(contains(plan.keep, 2)); // the tie goes to the reasoning row
        CHECK(!contains(plan.keep, 3));
        CHECK(keep_reason_of(plan, 2) == int(keep_reason::beacon));
        CHECK(evict_reason_of(plan, 3) == int(evict_reason::plain_low_mass));
        tie[3].attention_mass = 0.6; // a plain row with more mass wins
        CHECK(plan_eviction(tie, tie_cfg, plan, &error));
        CHECK(contains(plan.keep, 3) && !contains(plan.keep, 2));
        CHECK(evict_reason_of(plan, 2) == int(evict_reason::reasoning_low_mass));

        // ---- determinism and order preservation ----
        eviction_plan plan_a, plan_b;
        CHECK(plan_eviction(records, cfg, plan_a, &error));
        CHECK(plan_eviction(records, cfg, plan_b, &error));
        CHECK(plan_a.keep == plan_b.keep && plan_a.evict == plan_b.evict);
        CHECK(plan_a.keep_reason == plan_b.keep_reason && plan_a.evict_reason == plan_b.evict_reason);
        CHECK(std::is_sorted(plan_a.keep.begin(), plan_a.keep.end()));
        CHECK(std::is_sorted(plan_a.evict.begin(), plan_a.evict.end()));
        std::vector<size_t> all = plan_a.keep;
        all.insert(all.end(), plan_a.evict.begin(), plan_a.evict.end());
        std::sort(all.begin(), all.end());
        CHECK(all.size() == records.size());
        bool all_once = true;
        for (size_t i = 0; i < all.size(); ++i) all_once = all_once && all[i] == i;
        CHECK(all_once);

        // ---- budget edge cases ----
        config zero;
        zero.budget = 0;
        zero.recent_window = 3;
        CHECK(plan_eviction(records, zero, plan, &error));
        CHECK(plan.keep.empty() && plan.evict.size() == records.size());
        CHECK(plan.evict_reason.size() == records.size());
        CHECK(plan.kept_mass == 0.0);
        config ample;
        ample.budget = 1000;
        ample.recent_window = 3;
        CHECK(plan_eviction(records, ample, plan, &error));
        CHECK(plan.keep.size() == records.size() && plan.evict.empty());
        CHECK(std::abs(plan.kept_mass - plan.total_mass) < 1e-12);
        CHECK(plan.worthwhile);
        std::vector<token_record> none;
        config any;
        any.budget = 4;
        CHECK(plan_eviction(none, any, plan, &error));
        CHECK(plan.keep.empty() && plan.evict.empty());

        // ---- attention deviation on a synthetic stream ----
        std::mt19937 rng(97);
        std::normal_distribution<float> normal(0.0f, 1.0f);
        const size_t stream_rows = 48;
        const size_t dim = 8;
        std::vector<std::vector<float>> bases(6, std::vector<float>(dim));
        for (auto & base : bases) for (auto & x : base) x = normal(rng);
        std::vector<kv_row> rows;
        std::vector<token_record> stream;
        for (size_t i = 0; i < stream_rows; ++i) {
            std::vector<float> k = bases[i % 6], v = bases[(i + 3) % 6];
            for (auto & x : k) x += normal(rng) * 0.05f;
            for (auto & x : v) x += normal(rng) * 0.05f;
            rows.push_back(kv_row{ k, v });
            const bool reasoning = i >= 10 && i < 18; // thinking segment
            const double mass = 0.2 + 0.8 * std::exp(-double(stream_rows - i) / 12.0) + (reasoning ? 0.5 : 0.0);
            stream.push_back(make_record(int64_t(i), i == 0, reasoning,
                    std::exp(-double(stream_rows - i) / 24.0), mass));
        }
        config stream_cfg;
        stream_cfg.budget = 24;
        stream_cfg.recent_window = 8;
        CHECK(plan_eviction(stream, stream_cfg, plan, &error));
        CHECK(plan.keep.size() == 24);
        size_t kept_reasoning = 0;
        for (const size_t i : plan.keep) if (stream[i].is_reasoning) ++kept_reasoning;
        CHECK(kept_reasoning == 8); // the whole thinking span is retained
        double worst = 0.0;
        std::vector<float> last_query;
        for (int q = 0; q < 4; ++q) {
            std::vector<float> query(dim);
            for (auto & x : query) x = normal(rng);
            last_query = query;
            std::vector<float> kept_out, weights;
            CHECK(attention_kept(rows, plan, query, kept_out, &weights, &error));
            CHECK(weights.size() == plan.keep.size());
            double sum = 0.0;
            for (const float w : weights) sum += w;
            CHECK(std::abs(sum - 1.0) < 1e-5);
            worst = std::max(worst, max_abs_diff(kept_out, attention_full(rows, query)));
        }
        std::printf("beacon attention: kept %zu/%zu rows, max|kept - full| = %.6f\n",
                plan.keep.size(), stream_rows, worst);
        CHECK(worst <= 0.25);
        // Reader determinism.
        {
            std::vector<float> out_a, out_b;
            CHECK(attention_kept(rows, plan, last_query, out_a, nullptr, &error));
            CHECK(attention_kept(rows, plan, last_query, out_b, nullptr, &error));
            CHECK(out_a == out_b);
        }
        // A budget of 0 keeps nothing -> zero output and no weights.
        config zero_cfg = stream_cfg;
        zero_cfg.budget = 0;
        CHECK(plan_eviction(stream, zero_cfg, plan, &error));
        std::vector<float> zero_out, zero_weights;
        CHECK(attention_kept(rows, plan, last_query, zero_out, &zero_weights, &error));
        CHECK(zero_out == std::vector<float>(dim, 0.0f) && zero_weights.empty());

        // ---- refusals ----
        eviction_plan refused;
        auto bad_records = records;
        bad_records[3].position = -1;
        CHECK(!plan_eviction(bad_records, cfg, refused, &error));
        CHECK(!error.empty());
        bad_records = records;
        bad_records[3].position = bad_records[2].position;
        CHECK(!plan_eviction(bad_records, cfg, refused, &error));
        bad_records = records;
        bad_records[3].attention_mass = std::numeric_limits<double>::quiet_NaN();
        CHECK(!plan_eviction(bad_records, cfg, refused, &error));
        bad_records = records;
        bad_records[3].recency = -1.0;
        CHECK(!plan_eviction(bad_records, cfg, refused, &error));
        config bad_cfg = cfg;
        bad_cfg.beacon_weight = -0.5;
        CHECK(!plan_eviction(records, bad_cfg, refused, &error));
        bad_cfg = cfg;
        bad_cfg.min_kept_fraction = 1.5;
        CHECK(!plan_eviction(records, bad_cfg, refused, &error));
        // Reader refusals: a plan that does not cover the rows, or a bad query width.
        std::vector<float> refused_out;
        CHECK(!attention_kept(rows, eviction_plan{}, last_query, refused_out, nullptr, &error));
        eviction_plan reader_plan;
        CHECK(plan_eviction(stream, stream_cfg, reader_plan, &error));
        CHECK(!attention_kept(rows, reader_plan, std::vector<float>(dim - 1, 0.0f), refused_out, nullptr, &error));
        // The worthwhile flag: a tight budget that drops most of the mass.
        config strict_cfg;
        strict_cfg.budget = 2;
        strict_cfg.recent_window = 0;
        strict_cfg.min_kept_fraction = 0.99;
        CHECK(plan_eviction(records, strict_cfg, plan, &error));
        CHECK(!plan.worthwhile);

        // ---- FPS beacons fuse with the mass policy (CPU-21) ----
        {
            std::mt19937 fps_rng(101);
            std::normal_distribution<float> fps_normal(0.0f, 1.0f);
            const uint32_t segment = 32;
            const uint32_t fps_dim = 6;
            std::vector<float> embeddings(size_t(segment) * fps_dim);
            for (auto & x : embeddings) x = fps_normal(fps_rng);
            llama_beacon_config selector;
            selector.n_beacons = 4;
            selector.recent_window = 4;
            const std::vector<uint32_t> picked =
                    llama_beacon_select(embeddings.data(), segment, fps_dim, selector);
            CHECK(!picked.empty());
            CHECK(std::is_sorted(picked.begin(), picked.end()));
            // The FPS picks outside the recent window carry only a tiny mass.
            std::vector<token_record> stream_records;
            for (uint32_t i = 0; i < segment; ++i) {
                const bool is_pick = std::find(picked.begin(), picked.end(), i) != picked.end();
                const bool is_recent = i >= segment - selector.recent_window;
                const double mass = is_pick && !is_recent ? 0.001 : 0.01 * double(i + 1);
                stream_records.push_back(make_record(int64_t(i), i == 0, i >= 8 && i < 24,
                        std::exp(-double(segment - i) / 8.0), mass, is_pick));
            }
            config fps_policy;
            fps_policy.budget = 12;
            fps_policy.recent_window = 4;
            eviction_plan fps_plan;
            CHECK(plan_eviction(stream_records, fps_policy, fps_plan, &error));
            CHECK(fps_plan.keep.size() == 12); // the budget is still hard
            // Every FPS pick is kept: window picks as recent, the rest as fps.
            bool all_picks_kept = true;
            uint32_t expected_fps = 0;
            for (const uint32_t i : picked) {
                all_picks_kept = all_picks_kept && contains(fps_plan.keep, i);
                if (i < segment - selector.recent_window && i != 0) ++expected_fps;
            }
            CHECK(all_picks_kept);
            CHECK(fps_plan.fps_rows == expected_fps);
            CHECK(fps_plan.fps_rows > 0);
            // The lowest-mass FPS pick outside the window survives with its reason.
            uint32_t lowest = segment;
            for (const uint32_t i : picked) {
                if (i >= segment - selector.recent_window || i == 0) continue;
                if (lowest == segment || stream_records[i].attention_mass < stream_records[lowest].attention_mass) {
                    lowest = i;
                }
            }
            CHECK(lowest < segment);
            CHECK(keep_reason_of(fps_plan, lowest) == int(keep_reason::fps));
            CHECK(stream_records[lowest].attention_mass < 0.01 * double(segment));
            // Determinism.
            eviction_plan fps_again;
            CHECK(plan_eviction(stream_records, fps_policy, fps_again, &error));
            CHECK(fps_again.keep == fps_plan.keep && fps_again.keep_reason == fps_plan.keep_reason);
            CHECK(fps_again.fps_rows == fps_plan.fps_rows && fps_again.mass_rows == fps_plan.mass_rows);
        }

        // ---- 1118 attention-mass producer: captured weights -> policy input ----
        {
            // Two captured layers of a 2-head attention over 6 KV rows.
            const int32_t n_head = 2, n_kv = 6;
            std::vector<float> layer0 = {
                0.40f, 0.25f, 0.15f, 0.10f, 0.06f, 0.04f,
                0.05f, 0.05f, 0.10f, 0.20f, 0.30f, 0.30f,
            };
            std::vector<float> layer1 = {
                0.30f, 0.30f, 0.10f, 0.10f, 0.10f, 0.10f,
                0.10f, 0.10f, 0.10f, 0.10f, 0.30f, 0.30f,
            };
            attention_mass mass;
            CHECK(accumulate_attention_mass(layer0.data(), n_head, n_kv, mass, &error));
            CHECK(mass.layers == 1 && mass.rows.size() == size_t(n_kv));
            CHECK(std::fabs(mass.total - double(n_head)) < 1e-5);
            CHECK(accumulate_attention_mass(layer1.data(), n_head, n_kv, mass, &error));
            CHECK(mass.layers == 2);
            CHECK(std::fabs(mass.rows[0] - 0.85) < 1e-5 && std::fabs(mass.rows[5] - 0.74) < 1e-5);

            // Malformed inputs are refused without changing the accumulator.
            const attention_mass before = mass;
            std::vector<float> not_softmax = layer0;
            not_softmax[0] = 0.9f;
            CHECK(!accumulate_attention_mass(not_softmax.data(), n_head, n_kv, mass, &error));
            std::vector<float> negative = layer0;
            negative[1] = -0.1f;
            CHECK(!accumulate_attention_mass(negative.data(), n_head, n_kv, mass, &error));
            CHECK(!accumulate_attention_mass(nullptr, n_head, n_kv, mass, &error));
            CHECK(!accumulate_attention_mass(layer0.data(), 0, n_kv, mass, &error));
            CHECK(mass.layers == before.layers && mass.rows == before.rows && mass.total == before.total);

            // Rows map to positions: row 5 is unused (-1), rows 0..4 are the
            // tokens at positions 0..4, with the thinking segment [1, 4).
            std::vector<int64_t> positions = { 0, 1, 2, 3, 4, -1 };
            std::vector<token_record> records;
            CHECK(records_from_attention(mass, positions, 1, 4, 2.0, records, &error));
            CHECK(records.size() == 5);
            CHECK(records[0].position == 0 && records[4].position == 4);
            CHECK(records[0].is_reasoning == false && records[1].is_reasoning && records[3].is_reasoning);
            CHECK(records[4].is_reasoning == false);
            CHECK(records[0].recency < records[4].recency); // older decays more
            CHECK(std::fabs(records[4].recency - 1.0) < 1e-9);
            CHECK(std::fabs(records[0].recency - 0.25) < 1e-5); // half-life 2, age 4
            CHECK(records[0].attention_mass == mass.rows[0]);

            // The mass drives the policy: with a tight budget the high-mass
            // rows survive and the low-mass tail is evicted.
            config beacon_cfg;
            beacon_cfg.budget = 3;
            beacon_cfg.recent_window = 1;
            beacon_cfg.min_kept_fraction = 0.5;
            eviction_plan mass_plan;
            CHECK(plan_eviction(records, beacon_cfg, mass_plan, &error));
            CHECK(mass_plan.keep.size() == 3);
            CHECK(std::find(mass_plan.keep.begin(), mass_plan.keep.end(), 0) != mass_plan.keep.end());
            CHECK(std::find(mass_plan.keep.begin(), mass_plan.keep.end(), 4) != mass_plan.keep.end());
            CHECK(std::find(mass_plan.evict.begin(), mass_plan.evict.end(), 2) != mass_plan.evict.end());

            // Refusals: shape mismatch, duplicate positions, negative mass.
            CHECK(!records_from_attention(mass, { 0, 1 }, 1, 4, 2.0, records, &error));
            CHECK(!records_from_attention(mass, { 0, 1, 1, 3, 4, -1 }, 1, 4, 2.0, records, &error));
            attention_mass bad = mass;
            bad.rows[2] = -1.0;
            CHECK(!records_from_attention(bad, positions, 1, 4, 2.0, records, &error));
        }

        // ---- the LLAMA_BEACON_EVICT budget policy ----
        {
            config beacon;
            CHECK(!config_from_env(nullptr, 100, beacon)); // default off
            CHECK(!config_from_env("", 100, beacon));
            CHECK(!config_from_env("0", 100, beacon));
            CHECK(!config_from_env("-4", 100, beacon));     // invalid number
            CHECK(!config_from_env("4", 0, beacon));        // nothing to keep
            CHECK(config_from_env("1", 100, beacon));       // truthy: half
            CHECK(beacon.budget == 50 && beacon.recent_window == 12);
            CHECK(config_from_env("on", 100, beacon));      // a word is truthy too
            CHECK(beacon.budget == 50);
            CHECK(config_from_env("8", 100, beacon));       // explicit row budget
            CHECK(beacon.budget == 8 && beacon.recent_window == 2);
            CHECK(config_from_env("400", 100, beacon));     // clamped to the rows
            CHECK(beacon.budget == 100 && beacon.recent_window == 25);
            CHECK(config_from_env("1024", 100000, beacon)); // the recent window caps at 64
            CHECK(beacon.budget == 1024 && beacon.recent_window == 64);
        }

        // ---- capture is bounded to exactly one layer ----
        CHECK(capture_layer(nullptr, 32) == 16);
        CHECK(capture_layer("", 32) == 16);
        CHECK(capture_layer("3", 32) == 3);   // the layer the live run observed capturing
        CHECK(capture_layer("31", 32) == 31);
        CHECK(capture_layer("32", 32) == 16); // out of range falls back to the middle
        CHECK(capture_layer("-1", 32) == 16);
        CHECK(capture_layer("x", 32) == 16);
        CHECK(capture_layer("3x", 32) == 16);
        CHECK(capture_layer("3", 0) == -1);
        CHECK(capture_layer(nullptr, 1) == 0);

        std::printf("PASS beacon_kv checks=%u no_GPU=true\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL beacon_kv checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
