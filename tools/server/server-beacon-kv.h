#pragma once
// 1118 BeaconKV (reasoning-aware KV eviction) - first pure-math slice.
//
// Related source: src/llama-beacon-kv.{h,cpp} picks reasoning-segment beacons
// by farthest-point sampling over query embeddings and forces a recent window,
// and src/llama-kv-eviction.{h,cpp} (1113) plans emergency eviction with sinks,
// recency and heavy hitters. This slice is the server-side policy over token
// records: sinks first, then the recent window, then beacon/heavy-hitter rows
// ranked by accumulated attention mass, and the rest evicted lowest-first.
// A reference attention reader over the kept rows measures the effect.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "llama.h"

namespace server_beacon {

struct config {
    size_t budget            = 0;   // max kept rows (0 = keep nothing)
    size_t recent_window     = 64;  // newest rows always kept, up to the budget
    double beacon_weight     = 1.0; // reasoning rows' attention-mass multiplier
    double min_kept_fraction = 0.0; // worthwhile = kept mass >= fraction * total
};

struct token_record {
    int64_t position       = -1;  // sequence position, >= 0 and unique
    bool    is_sink        = false;
    bool    is_reasoning   = false;
    double  recency        = 0.0; // decayed use score, >= 0 (tie-breaker)
    double  attention_mass = 0.0; // accumulated attention, >= 0
    bool    is_fps_beacon  = false; // selected by the FPS beacon selector (src/llama-beacon-kv)
};

// Plan layout version: v2 adds the FPS phase and its counters.
constexpr uint32_t kPlanVersion = 2;

enum class keep_reason : uint8_t { sink = 0, recent = 1, beacon = 2, mass = 3, fps = 4 };

enum class evict_reason : uint8_t {
    plain_low_mass     = 0, // plain token lost to higher-mass rows
    reasoning_low_mass = 1, // reasoning beacon lost to higher-mass beacons
    outside_window     = 2, // no sink, no recency, no attention
};

struct eviction_plan {
    std::vector<size_t> keep;  // ascending record indices
    std::vector<size_t> evict; // ascending record indices
    std::vector<keep_reason> keep_reason;   // parallel to keep
    std::vector<evict_reason> evict_reason; // parallel to evict
    double kept_mass  = 0.0;
    double total_mass = 0.0;
    size_t fps_rows   = 0; // kept because of the FPS signal
    size_t mass_rows  = 0; // kept by the mass ranking (beacon or plain)
    bool   worthwhile = true; // kept_mass >= min_kept_fraction * total_mass
};

// Deterministic policy: fixed phase order (sinks, recent window, FPS beacons,
// competitive), explicit tie-breaks (effective mass, reasoning, recency,
// position, index) and ascending output indices. Sinks have first priority;
// when they do not all fit in the budget, ascending record order wins. A
// budget of 0 keeps nothing; a budget of at least the record count keeps
// everything. Invalid records or configs are refused.
bool plan_eviction(const std::vector<token_record> & records, const config & cfg,
        eviction_plan & out, std::string * error = nullptr);

struct kv_row {
    std::vector<float> k;
    std::vector<float> v;
};

// Exact softmax attention over the kept rows (rows[i] belongs to record i).
// weights receive the normalized weights over the kept rows only.
bool attention_kept(const std::vector<kv_row> & rows, const eviction_plan & plan,
        const std::vector<float> & query, std::vector<float> & out,
        std::vector<float> * weights = nullptr, std::string * error = nullptr);

// Dense reference over every row.
std::vector<float> attention_full(const std::vector<kv_row> & rows, const std::vector<float> & query);

// ---- 1118 attention-mass producer ----
// The policy ranks by accumulated attention mass, but nothing produced it: the
// 1265 capture API (llama_get_attention_weights) now exposes one layer's
// [n_head, n_kv] softmax rows, and this bridge folds them into the mass the
// policy and the FPS selector consume.
struct attention_mass {
    std::vector<double> rows; // per KV row, summed over captured layers
    uint32_t layers = 0;      // captured layers folded in
    double total = 0.0;       // sum of every row
    void clear() { rows.clear(); layers = 0; total = 0.0; }
};

// Adds one captured layer: weights is [n_head, n_kv] row-major and every head
// row must be a finite softmax distribution (sums to 1 within tolerance). Rows
// accumulate across layers. Refuses a null buffer, non-positive shapes or a
// malformed distribution without changing the accumulator.
bool accumulate_attention_mass(const float * weights, int32_t n_head, int32_t n_kv,
        attention_mass & out, std::string * error = nullptr);

// Builds the token records the eviction policy consumes from the accumulated
// mass. positions[row] is the token position of the row (-1 = unused row,
// skipped). A position inside [think_begin, think_end) is a reasoning token.
// recency decays with the distance from the newest position:
// exp(-ln2 * age / recency_half_life) (half-life <= 0 disables it). The output
// is ordered by position and every record carries its row's mass.
bool records_from_attention(const attention_mass & mass, const std::vector<int64_t> & positions,
        int64_t think_begin, int64_t think_end, double recency_half_life,
        std::vector<token_record> & out, std::string * error = nullptr);

// ---- 1118 live consumer: evict the low-mass cells of one sequence ----
// Uses a captured layer's attention (llama_set_attention_capture() must have
// been set on `layer` before the last decode; only the non-FA path
// materializes the weights) to plan an eviction and actually remove the
// evicted cells from the cache. The full sequence state is archived first with
// the existing llama_state_seq_get_data(): if the archive cannot be written,
// nothing is evicted (fail closed). The archive is the existing serialization
// and restores the sequence exactly.
struct evicted_state {
    std::vector<uint8_t>  archive;           // full sequence state before eviction
    std::vector<uint32_t> evicted_positions; // ascending
    size_t kept_rows = 0;
};

bool evict_low_mass(llama_context * ctx, int32_t seq_id, int32_t layer, const config & cfg,
        evicted_state & out, std::string * error = nullptr);

// Parses the server switch LLAMA_BEACON_EVICT for a sequence of `used_rows`
// rows. Unset, empty or "0" is off. A value > 1 is the row budget to keep; a
// value of 1 (or a non-numeric truthy word) keeps half of the used rows. The
// recent window is a quarter of the budget, at most 64 rows. Returns false when
// the switch is off or invalid.
bool config_from_env(const char * value, size_t used_rows, config & out);

// The one layer the capture is allowed to touch. `override_value` is
// LLAMA_BEACON_EVICT_LAYER: a layer index in [0, n_layer) wins, anything else
// falls back to the middle layer. Returns -1 when n_layer <= 0. SAFETY BOUND:
// capturing many layers materialized a full score matrix per layer and
// crashed the GPU driver, so the hook is limited to exactly one layer.
int32_t capture_layer(const char * override_value, int32_t n_layer);

} // namespace server_beacon
