#pragma once
// 1228 Bit-plane Q8 for self-drafting - first slice.
//
// A Q8 weight row is a sequence of int8 values. The high bit planes carry most
// of the magnitude, so a draft dot product over only the high planes can skip
// every product whose plane value is zero. This slice is the plane extraction
// and the measured draft-vs-exact error and skip rate; wiring it into the draft
// context is a later slice.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace server_bitplane {

// Top `bits` of each int8 value, sign preserved (e.g. 1 bit = the sign plane,
// 8 bits = the exact value). `bits` must be 1..8.
std::vector<int8_t> high_plane(const int8_t * values, size_t n, int bits);

// Exact int8 dot product.
double exact_dot(const int8_t * a, const int8_t * b, size_t n);

// Draft dot product over the high planes. A product whose plane value is zero
// on either side is skipped and counted in `skipped` (optional).
double draft_dot(const int8_t * a, const int8_t * b, size_t n, int bits, size_t * skipped = nullptr);

// Per-block least-squares scale of the original values onto their plane values:
// values[i] ~= scale[block(i)] * high_plane(values[i]). Computed once for a
// static weight row (or per activation block) and reused by the scaled draft.
std::vector<float> block_scales(const int8_t * values, size_t n, int bits, size_t block);

// Scale-corrected draft dot product: the plane products of each block are
// rescaled by both blocks' fitted scales, which compensates the truncation
// bias of the naive plane draft. Zero-plane products are skipped and counted.
double draft_dot_scaled(const int8_t * a, const int8_t * b, size_t n, int bits, size_t block,
        const std::vector<float> & scale_a, const std::vector<float> & scale_b,
        size_t * skipped = nullptr);

// Mixed-precision draft: the `exact_blocks` blocks with the largest estimated
// contribution are computed exactly, the rest use the scaled plane draft. This
// spends the multiply budget where the truncation error is concentrated.
double draft_dot_mixed(const int8_t * a, const int8_t * b, size_t n, int bits, size_t block,
        size_t exact_blocks, const std::vector<float> & scale_a, const std::vector<float> & scale_b,
        size_t * skipped = nullptr);

// Calibration pass: each block's measured |exact - scaled-plane| error on the
// supplied data. Ranking by this (instead of by an a-priori proxy) spends the
// exact-block budget where the error actually is.
std::vector<double> calibrate_block_errors(const int8_t * a, const int8_t * b, size_t n, int bits, size_t block);

// Column-subsampled calibration: the same per-block error estimate from every
// `stride`-th column, rescaled by the stride. Cost drops by the stride while
// the ranking stays usable (blocks change slowly across positions).
std::vector<double> calibrate_block_errors_subsampled(const int8_t * a, const int8_t * b, size_t n,
        int bits, size_t block, size_t stride);

// Cross-position calibration reuse: the ranking is kept until the periodic
// refresh or until the fresh estimate drifts beyond a bound.
struct calibration_reuse_config {
    size_t period      = 8;    // positions between forced re-rankings
    double drift_bound = 0.25; // L1 relative change that forces a re-ranking
};

class calibration_reuser {
public:
    using config = calibration_reuse_config;
    explicit calibration_reuser(config cfg = {});

    // True when position `position` must re-rank given the fresh estimate.
    bool needs_recalibration(size_t position, const std::vector<double> & fresh_error) const;
    void commit(const std::vector<double> & fresh_error);
    const std::vector<double> & ranking() const { return ranking_; }
    size_t reranks() const { return reranks_; }

    // Measured L1 relative drift between two error vectors (0 when either is empty).
    static double drift(const std::vector<double> & previous, const std::vector<double> & fresh);

private:
    config cfg_;
    std::vector<double> ranking_;
    bool has_ranking_ = false;
    size_t reranks_ = 0;
};

// The draft context: it borrows the target model's weight row (a view, never a
// copy), prepares its planes and scales once, and drafts each activation with
// the calibration-reuse policy. This is the integration seam; binding it to a
// llama_model tensor and measuring acceptance is the remaining step.
class draft_context {
public:
    explicit draft_context(size_t block = 32, int bits = 4, size_t exact_blocks = 32,
            calibration_reuse_config reuse = {});

    // Borrows the weight row; the caller keeps it alive.
    void bind_weights(const int8_t * weight, size_t n);
    bool bound() const { return weight_ != nullptr; }

    // Drafts one activation against the bound weights. `skipped` counts
    // skipped products, `recalibrated` says whether the ranking was refreshed.
    double draft(const int8_t * activation, size_t n, size_t * skipped = nullptr,
            bool * recalibrated = nullptr);

    size_t positions() const { return positions_; }
    size_t reranks() const { return reuser_.reranks(); }

private:
    size_t block_;
    int bits_;
    size_t exact_blocks_;
    calibration_reuser reuser_;
    const int8_t * weight_ = nullptr;
    size_t n_ = 0;
    std::vector<float> scale_weight_;
    size_t positions_ = 0;
};

// Q8_0 tensor view: 32 int8 values per block with one fp16 scale, interleaved
// in 34-byte blocks (the GGML Q8_0 layout). The binding extracts the values into
// one contiguous row at bind time and keeps the block scales, so a
// draft_context can borrow a real model tensor's row.
class q8_binding {
public:
    static constexpr size_t block       = 32;
    static constexpr size_t block_bytes = 34; // fp16 scale + 32 int8

    // `data` points at n_elements/32 consecutive Q8_0 blocks.
    bool bind(const void * data, size_t n_elements, std::string * error = nullptr);

    const int8_t * values() const { return values_.data(); }
    const float * scales() const { return scales_.data(); }
    size_t size() const { return values_.size(); }

private:
    std::vector<int8_t> values_;
    std::vector<float> scales_;
};

// Acceptance accounting for a draft run beside the target: how many proposed
// tokens the target actually accepted, their mean accepted length and the
// acceptance rate. This is the measurement half of the decode-loop slice.
struct acceptance_stats {
    size_t proposed = 0;
    size_t accepted = 0;
    size_t steps    = 0;

    double acceptance_rate() const { return proposed == 0 ? 0.0 : double(accepted) / double(proposed); }
    double mean_accepted_length() const { return steps == 0 ? 0.0 : double(accepted) / double(steps); }
};

// The longest common prefix of the draft and the target's continuation is
// accepted; the first mismatch (or the target ending) rejects the rest.
acceptance_stats verify_draft(const std::vector<int32_t> & draft, const std::vector<int32_t> & target);

// Bounded aggregation over decode steps.
class acceptance_tracker {
public:
    void record(const std::vector<int32_t> & draft, const std::vector<int32_t> & target);
    const acceptance_stats & total() const { return total_; }
    void reset() { total_ = {}; }

private:
    acceptance_stats total_;
};

// The measured receipt of one draft-vs-target comparison: acceptance plus the
// wall time spent drafting and verifying, turned into the tok/s figures with
// and without the draft.
struct draft_receipt {
    acceptance_stats acceptance;
    double draft_ms = 0.0;   // time spent producing the drafts
    double target_ms = 0.0;  // time spent verifying them (target forward)

    // Target-only throughput: the accepted tokens (plus the one the target
    // samples after the last accepted token) over the target time.
    double tok_per_sec_without() const;
    // Drafted throughput: draft+target time for the accepted tokens.
    double tok_per_sec_with() const;

    std::string to_json() const;
};

// The predictive draft's token choice: score a bounded candidate set with the
// bit-plane draft over the Q8_0 output rows and return the best candidate.
struct candidate_choice {
    int32_t token = -1;
    double  score = 0.0;
};

// `hidden` is the previous decode's hidden state (already available before the
// next target forward), `output_rows` the Q8_0 output tensor as n_vocab rows of
// n_embd values. The hidden state is quantized to int8 activations; each
// candidate row is drafted and the highest draft score wins.
// The bounded candidate set: ids of the k largest logits, descending.
std::vector<int32_t> bitplane_top_candidates(const float * logits, size_t n_vocab, size_t k);

candidate_choice bitplane_select_candidate(
        const std::vector<float> & hidden,
        const void * output_rows, size_t n_vocab, size_t n_embd,
        const std::vector<int32_t> & candidates,
        size_t block = 32, int bits = 4, size_t exact_blocks = 16, bool normalize = false);

// Draft accounting in two distinct units: a draft is one propose/accept call,
// a token is one proposed/accepted token. Empty operations count nothing.
struct draft_accounting {
    size_t drafts = 0;
    size_t proposed_tokens = 0;
    size_t accepted_drafts = 0;
    size_t accepted_tokens = 0;

    void propose(size_t n_tokens) {
        if (n_tokens == 0) return;
        ++drafts;
        proposed_tokens += n_tokens;
    }
    void accept(size_t n_tokens) {
        if (n_tokens == 0) return;
        ++accepted_drafts;
        accepted_tokens += n_tokens;
    }
};

// Multi-token proposal: `rows` holds n_rows consecutive Q8_0 rows (row-major)
// and the returned indices are into that compact set. Each step selects the
// best row for the current activation, then feeds the chosen row back as the
// next activation. Bounded by max_tokens, stops on a repeat (loop guard).
std::vector<uint32_t> bitplane_propose_chain(
        const std::vector<float> & hidden, const void * rows, size_t n_rows,
        size_t n_embd, size_t max_tokens, size_t block = 32, int bits = 4,
        size_t exact_blocks = 16, bool normalize = false);

// Per-block cosine-normalized draft: each block contributes its plane product
// divided by sqrt(sum pa^2 * sum pb^2), so a block with a large scale cannot
// dominate the ranking. Sum over blocks; a fully aligned pair scores n_blocks.
double draft_dot_normalized(const int8_t * a, const int8_t * b, size_t n, int bits, size_t block);

// Mixed draft with calibration-ranked exact blocks (same skip policy).
double draft_dot_calibrated(const int8_t * a, const int8_t * b, size_t n, int bits, size_t block,
        size_t exact_blocks, const std::vector<float> & scale_a, const std::vector<float> & scale_b,
        const std::vector<double> & block_error, size_t * skipped = nullptr);

} // namespace server_bitplane
