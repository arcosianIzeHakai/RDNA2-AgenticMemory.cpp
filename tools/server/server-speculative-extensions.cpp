#include "server-speculative-extensions.h"

#include "hash/hash.h"
#include "miniz.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <unordered_set>

#if defined(_WIN32)
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    include <windows.h>
#endif

namespace server_speculative_ext {

namespace {

void write_u64_le(uint8_t * dst, uint64_t val) noexcept {
    for (size_t i = 0; i < 8; ++i) {
        dst[i] = static_cast<uint8_t>((val >> (8 * i)) & 0xFFU);
    }
}

uint64_t read_u64_le(const uint8_t * src) noexcept {
    uint64_t val = 0;
    for (size_t i = 0; i < 8; ++i) {
        val |= (static_cast<uint64_t>(src[i]) << (8 * i));
    }
    return val;
}

std::string to_lower_ascii(std::string s) {
    for (char & c : s) {
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
    }
    return s;
}

const char * draft_source_name(DraftSource s) noexcept {
    switch (s) {
        case DraftSource::ExactRetrieval: return "exact_retrieval";
        case DraftSource::ReplayMemo:     return "replay_memo";
        case DraftSource::SssdSuffix:     return "sssd_suffix";
        case DraftSource::NeuralNgram:    return "neural_ngram";
    }
    return "unknown";
}

uint32_t source_priority(CorpusSegmentKind k) noexcept {
    switch (k) {
        case CorpusSegmentKind::SelfOutput:     return 3;
        case CorpusSegmentKind::Prompt:         return 2;
        case CorpusSegmentKind::ArchivedCorpus: return 1;
    }
    return 0;
}

} // namespace

// ---------------------------------------------------------------------------
// token_bitset_prefilter
// ---------------------------------------------------------------------------

token_bitset_prefilter::token_bitset_prefilter(uint32_t n_vocab) {
    reset(n_vocab);
}

void token_bitset_prefilter::reset(uint32_t n_vocab) {
    n_vocab_  = n_vocab;
    set_bits_ = 0;
    const size_t n_words = (static_cast<size_t>(n_vocab_) + 63ULL) / 64ULL;
    words_.assign(n_words, 0ULL);
}

bool token_bitset_prefilter::is_valid_token(int32_t token) const noexcept {
    return token >= 0 && static_cast<uint32_t>(token) < n_vocab_;
}

void token_bitset_prefilter::insert(int32_t token) {
    if (!is_valid_token(token)) {
        return;
    }
    const size_t idx  = static_cast<size_t>(token);
    const size_t word = idx >> 6U;
    const uint64_t mask = 1ULL << (idx & 63U);
    if ((words_[word] & mask) == 0ULL) {
        words_[word] |= mask;
        ++set_bits_;
    }
}

void token_bitset_prefilter::build(const std::vector<int32_t> & tokens, uint32_t n_vocab) {
    reset(n_vocab);
    for (int32_t tok : tokens) {
        insert(tok);
    }
}

bool token_bitset_prefilter::may_contain(int32_t token) const noexcept {
    if (!is_valid_token(token)) {
        return false;
    }
    const size_t idx  = static_cast<size_t>(token);
    const size_t word = idx >> 6U;
    const uint64_t mask = 1ULL << (idx & 63U);
    return (words_[word] & mask) != 0ULL;
}

// ---------------------------------------------------------------------------
// sssd_speculator
// ---------------------------------------------------------------------------

sssd_speculator::sssd_speculator(SssdConfig cfg)
    : config_(cfg) {
    if (config_.min_match_len == 0) {
        config_.min_match_len = 1;
    }
    if (config_.max_query_len == 0) {
        config_.max_query_len = 1;
    }
}

void sssd_speculator::build(
        const std::vector<int32_t> & prompt_tokens,
        const std::vector<int32_t> & self_output_tokens,
        const std::vector<int32_t> & archived_corpus_tokens,
        uint32_t n_vocab) {
    n_vocab_ = n_vocab;
    corpus_.clear();
    segment_id_.clear();
    segment_kind_.clear();
    sa_.clear();
    rank_.clear();
    lcp_.clear();
    prefilter_.reset(n_vocab_);

    const auto append_segment = [&](const std::vector<int32_t> & seg, CorpusSegmentKind kind) {
        if (seg.empty()) {
            return;
        }
        const uint32_t seg_idx = static_cast<uint32_t>(segment_kind_.size());
        segment_kind_.push_back(kind);
        for (int32_t tok : seg) {
            corpus_.push_back(tok);
            segment_id_.push_back(seg_idx);
            if (n_vocab_ > 0) {
                prefilter_.insert(tok);
            }
        }
        // Unique negative sentinel isolating each segment.
        const int32_t sentinel = (std::numeric_limits<int32_t>::min)() + static_cast<int32_t>(seg_idx) + 1;
        corpus_.push_back(sentinel);
        segment_id_.push_back(seg_idx);
    };

    append_segment(prompt_tokens, CorpusSegmentKind::Prompt);
    append_segment(self_output_tokens, CorpusSegmentKind::SelfOutput);
    append_segment(archived_corpus_tokens, CorpusSegmentKind::ArchivedCorpus);

    const size_t n = corpus_.size();
    if (n == 0) {
        return;
    }

    sa_.resize(n);
    rank_.resize(n);
    lcp_.assign(n, 0);

    if (n == 1) {
        sa_[0]   = 0;
        rank_[0] = 0;
        return;
    }

    // Initial coordinate compression of token IDs into [0, alpha - 1].
    std::vector<uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0U);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        if (corpus_[a] != corpus_[b]) {
            return corpus_[a] < corpus_[b];
        }
        return a < b;
    });

    uint32_t cur_rank = 0;
    rank_[order[0]]   = 0;
    for (size_t i = 1; i < n; ++i) {
        if (corpus_[order[i]] != corpus_[order[i - 1]]) {
            ++cur_rank;
        }
        rank_[order[i]] = cur_rank;
    }

    // O(N log N) prefix-doubling suffix array construction using radix sort.
    std::vector<uint32_t> tmp_sa(n);
    std::vector<uint32_t> tmp_rank(n);
    std::vector<uint32_t> cnt;
    uint32_t classes = cur_rank + 1;

    for (size_t i = 0; i < n; ++i) {
        sa_[i] = order[i];
    }

    for (size_t k = 1; k < n && classes < n; k <<= 1U) {
        // Sort by second key: rank_[i + k] + 1 (or 0 if out of range).
        const uint32_t bucket_count = classes + 1;
        cnt.assign(bucket_count, 0);
        for (size_t i = 0; i < n; ++i) {
            const uint32_t key2 = (i + k < n) ? (rank_[i + k] + 1U) : 0U;
            ++cnt[key2];
        }
        for (size_t b = 1; b < bucket_count; ++b) {
            cnt[b] += cnt[b - 1];
        }
        for (size_t idx = n; idx > 0; --idx) {
            const uint32_t pos  = sa_[idx - 1];
            const uint32_t key2 = (pos + k < n) ? (rank_[pos + k] + 1U) : 0U;
            tmp_sa[--cnt[key2]] = pos;
        }

        // Stable sort by first key: rank_[pos].
        cnt.assign(classes, 0);
        for (size_t i = 0; i < n; ++i) {
            ++cnt[rank_[tmp_sa[i]]];
        }
        for (size_t b = 1; b < classes; ++b) {
            cnt[b] += cnt[b - 1];
        }
        for (size_t idx = n; idx > 0; --idx) {
            const uint32_t pos = tmp_sa[idx - 1];
            sa_[--cnt[rank_[pos]]] = pos;
        }

        tmp_rank[sa_[0]] = 0;
        uint32_t new_classes = 1;
        for (size_t i = 1; i < n; ++i) {
            const uint32_t a = sa_[i - 1];
            const uint32_t b = sa_[i];
            const uint32_t a2 = (a + k < n) ? (rank_[a + k] + 1U) : 0U;
            const uint32_t b2 = (b + k < n) ? (rank_[b + k] + 1U) : 0U;
            if (rank_[a] != rank_[b] || a2 != b2) {
                ++new_classes;
            }
            tmp_rank[b] = new_classes - 1;
        }
        rank_.swap(tmp_rank);
        classes = new_classes;
    }

    // Kasai's O(N) LCP array construction.
    uint32_t h = 0;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t r = rank_[i];
        if (r == 0) {
            h = 0;
            continue;
        }
        const uint32_t j = sa_[r - 1];
        while (i + h < n && j + h < n && corpus_[i + h] == corpus_[j + h] &&
               segment_id_[i + h] == segment_id_[i] && segment_id_[j + h] == segment_id_[j]) {
            ++h;
        }
        lcp_[r] = h;
        if (h > 0) {
            --h;
        }
    }
}

uint32_t sssd_speculator::compute_draft_len(
        double recent_accept_rate,
        double pending_cost_ms,
        uint32_t ctx_depth) const noexcept {
    if (recent_accept_rate < config_.viability_accept_rate) {
        return 0;
    }
    const double clamped_accept = std::clamp(recent_accept_rate, 0.0, 1.0);
    const double span = static_cast<double>(
            config_.max_draft_len > config_.min_draft_len
                    ? (config_.max_draft_len - config_.min_draft_len)
                    : 0U);
    const double base_len = static_cast<double>(config_.min_draft_len) + clamped_accept * span;

    const double cost_scale = std::max(1.0, config_.cost_penalty_scale_ms);
    const double cost_factor = 1.0 / (1.0 + std::max(0.0, pending_cost_ms) / cost_scale);

    double depth_factor = 1.0;
    if (ctx_depth > config_.ctx_depth_penalty_start && config_.ctx_depth_penalty_span > 0) {
        const double excess = static_cast<double>(ctx_depth - config_.ctx_depth_penalty_start);
        depth_factor = 1.0 / (1.0 + excess / static_cast<double>(config_.ctx_depth_penalty_span));
    }

    const double raw = base_len * cost_factor * depth_factor;
    if (raw < 0.5) {
        return 0;
    }
    const uint32_t rounded = static_cast<uint32_t>(std::lround(raw));
    return std::clamp(rounded, config_.min_draft_len, config_.max_draft_len);
}

int sssd_speculator::compare_suffix_to_query(uint32_t sa_pos, const int32_t * q, size_t qlen) const noexcept {
    const size_t n = corpus_.size();
    for (size_t i = 0; i < qlen; ++i) {
        if (sa_pos + i >= n) {
            return -1;
        }
        const int32_t c = corpus_[sa_pos + i];
        if (c != q[i]) {
            return (c < q[i]) ? -1 : 1;
        }
    }
    return 0;
}

SssdDraftResult sssd_speculator::draft_detailed(
        const std::vector<int32_t> & query,
        size_t max_draft,
        bool use_prefilter) const {
    SssdDraftResult res;
    if (corpus_.empty() || sa_.empty() || query.empty() || max_draft == 0) {
        return res;
    }

    const size_t q_len = std::min(query.size(), static_cast<size_t>(config_.max_query_len));
    const int32_t * q_ptr = query.data() + (query.size() - q_len);
    size_t max_probe = q_len;

    if (use_prefilter && n_vocab_ > 0) {
        size_t valid_tail = 0;
        while (valid_tail < q_len && prefilter_.may_contain(q_ptr[q_len - 1 - valid_tail])) {
            ++valid_tail;
        }
        if (valid_tail < static_cast<size_t>(config_.min_match_len)) {
            res.prefilter_skipped = true;
            return res;
        }
        max_probe = std::min(max_probe, valid_tail);
    }

    const size_t n = sa_.size();
    for (size_t len = max_probe; len >= static_cast<size_t>(config_.min_match_len); --len) {
        const int32_t * q_sub = q_ptr + (q_len - len);

        // Lower bound in sa_ where suffix >= q_sub[0..len).
        size_t lo = 0;
        size_t hi = n;
        while (lo < hi) {
            const size_t mid = lo + (hi - lo) / 2;
            if (compare_suffix_to_query(sa_[mid], q_sub, len) < 0) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        const size_t range_begin = lo;
        if (range_begin >= n || compare_suffix_to_query(sa_[range_begin], q_sub, len) != 0) {
            continue;
        }

        // Upper bound in sa_ using LCP / binary search.
        lo = range_begin;
        hi = n;
        while (lo < hi) {
            const size_t mid = lo + (hi - lo) / 2;
            if (compare_suffix_to_query(sa_[mid], q_sub, len) <= 0) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        const size_t range_end = lo;

        // Gather valid in-segment continuations across all matched positions.
        struct CandidateOcc {
            uint32_t          pos;
            int32_t           next_tok;
            size_t            avail_len;
            CorpusSegmentKind kind;
        };
        std::vector<CandidateOcc> valid_occ;
        std::unordered_map<int32_t, uint32_t> next_tok_freq;

        for (size_t idx = range_begin; idx < range_end; ++idx) {
            const uint32_t pos = sa_[idx];
            if (pos + len >= corpus_.size()) {
                continue;
            }
            const uint32_t seg = segment_id_[pos];
            if (segment_id_[pos + len] != seg) {
                continue;
            }
            const int32_t next_tok = corpus_[pos + len];
            // Check not hitting the trailing negative sentinel.
            if (next_tok == (std::numeric_limits<int32_t>::min)() + static_cast<int32_t>(seg) + 1) {
                continue;
            }
            size_t avail = 0;
            while (avail < max_draft && pos + len + avail < corpus_.size() &&
                   segment_id_[pos + len + avail] == seg) {
                const int32_t tok = corpus_[pos + len + avail];
                if (tok == (std::numeric_limits<int32_t>::min)() + static_cast<int32_t>(seg) + 1) {
                    break;
                }
                ++avail;
            }
            if (avail == 0) {
                continue;
            }
            ++next_tok_freq[next_tok];
            valid_occ.push_back({pos, next_tok, avail, segment_kind_[seg]});
        }

        if (valid_occ.empty()) {
            continue;
        }

        auto best_it = valid_occ.begin();
        uint32_t best_freq = next_tok_freq[best_it->next_tok];
        for (auto it = valid_occ.begin() + 1; it != valid_occ.end(); ++it) {
            const uint32_t f = next_tok_freq[it->next_tok];
            if (f > best_freq) {
                best_freq = f;
                best_it   = it;
            } else if (f == best_freq) {
                const uint32_t p_new = source_priority(it->kind);
                const uint32_t p_old = source_priority(best_it->kind);
                if (p_new > p_old ||
                    (p_new == p_old && it->avail_len > best_it->avail_len) ||
                    (p_new == p_old && it->avail_len == best_it->avail_len && it->pos < best_it->pos)) {
                    best_it = it;
                }
            }
        }

        res.matched_len            = static_cast<uint32_t>(len);
        res.match_count            = static_cast<uint32_t>(range_end - range_begin);
        res.best_continuation_freq = best_freq;
        res.source_kind            = best_it->kind;
        res.tokens.reserve(best_it->avail_len);
        for (size_t k = 0; k < best_it->avail_len; ++k) {
            res.tokens.push_back(corpus_[best_it->pos + len + k]);
        }
        return res;
    }

    return res;
}

std::vector<int32_t> sssd_speculator::draft(const std::vector<int32_t> & query, size_t max_draft) const {
    return draft_detailed(query, max_draft, true).tokens;
}

nlohmann::json sssd_speculator::serialize_sa_header_json() const {
    return nlohmann::json{
        {"format", "SSSD_SA1"},
        {"distinct_from_sam", true},
        {"corpus_size", corpus_.size()},
        {"sa_size", sa_.size()},
        {"lcp_size", lcp_.size()},
        {"n_vocab", n_vocab_},
        {"prefilter_set_bits", prefilter_.set_bit_count()},
    };
}

// ---------------------------------------------------------------------------
// anisotropic_tree_planner (Goose)
// ---------------------------------------------------------------------------

double anisotropic_tree_planner::source_confidence(DraftSource src) noexcept {
    switch (src) {
        case DraftSource::ExactRetrieval: return 0.95;
        case DraftSource::ReplayMemo:     return 0.85;
        case DraftSource::SssdSuffix:     return 0.65;
        case DraftSource::NeuralNgram:    return 0.40;
    }
    return 0.25;
}

nlohmann::json SpecTreePlan::to_json() const {
    nlohmann::json arr = nlohmann::json::array();
    for (const auto & n : nodes) {
        arr.push_back(nlohmann::json{
            {"node_id", n.node_id},
            {"parent_id", n.parent_id},
            {"token", n.token},
            {"depth", n.depth},
            {"source", draft_source_name(n.source)},
            {"confidence", n.confidence},
            {"cumulative_score", n.cumulative_score},
        });
    }
    return nlohmann::json{
        {"speculation_enabled", speculation_enabled},
        {"disable_reason", disable_reason},
        {"best_expected_accept_rate", best_expected_accept_rate},
        {"crossover_threshold", crossover_threshold},
        {"node_count", nodes.size()},
        {"nodes", std::move(arr)},
    };
}

SpecTreePlan anisotropic_tree_planner::build_tree(
        const std::vector<DraftCandidate> & candidates,
        const TreePlannerConfig & cfg) const {
    SpecTreePlan plan;

    const double base_step = std::max(0.1, cfg.base_step_ms);
    const double cost_ratio = std::clamp(cfg.verify_cost_per_token_ms / base_step, 0.0, 0.95);
    plan.crossover_threshold = std::max(cfg.min_accept_crossover, cost_ratio);

    if (candidates.empty() || cfg.max_tree_nodes == 0 || cfg.max_depth == 0) {
        plan.speculation_enabled = false;
        plan.disable_reason      = "no_candidates_or_zero_budget";
        return plan;
    }

    // Score and sort candidates anisotropically by source confidence * expected acceptance.
    struct RankedCand {
        size_t index;
        double effective_score;
        double effective_accept;
    };
    std::vector<RankedCand> ranked;
    ranked.reserve(candidates.size());

    double best_accept = 0.0;
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (candidates[i].tokens.empty()) {
            continue;
        }
        const double src_conf = source_confidence(candidates[i].source);
        const double exp_acc  = candidates[i].expected_accept_rate > 0.0
                ? candidates[i].expected_accept_rate
                : src_conf;
        best_accept = std::max(best_accept, exp_acc);
        ranked.push_back({i, src_conf * exp_acc, exp_acc});
    }

    plan.best_expected_accept_rate = best_accept;
    if (ranked.empty()) {
        plan.speculation_enabled = false;
        plan.disable_reason      = "all_candidates_empty";
        return plan;
    }

    if (best_accept < plan.crossover_threshold) {
        plan.speculation_enabled = false;
        plan.disable_reason      = "acceptance_below_cost_crossover";
        return plan;
    }

    std::sort(ranked.begin(), ranked.end(), [](const RankedCand & a, const RankedCand & b) {
        return a.effective_score > b.effective_score;
    });

    plan.speculation_enabled = true;
    std::unordered_map<int32_t, uint32_t> child_count;

    for (const auto & rc : ranked) {
        if (rc.effective_accept < plan.crossover_threshold) {
            continue;
        }
        const auto & cand = candidates[rc.index];
        const double src_conf = source_confidence(cand.source);
        // Anisotropic depth cap: higher-confidence sources earn deeper paths.
        const uint32_t allowed_depth = std::min<uint32_t>(
                cfg.max_depth,
                std::max<uint32_t>(1U, static_cast<uint32_t>(std::lround(cfg.max_depth * src_conf))));

        int32_t parent_id = -1;
        double cum_score  = 1.0;

        const size_t steps = std::min<size_t>(cand.tokens.size(), allowed_depth);
        for (size_t d = 0; d < steps; ++d) {
            const int32_t tok = cand.tokens[d];
            const double tok_p = (d < cand.token_probs.size() && cand.token_probs[d] > 0.0)
                    ? std::clamp(cand.token_probs[d], 0.0, 1.0)
                    : src_conf;
            cum_score *= tok_p;

            // Prune tail if cumulative branch score drops below half the crossover threshold.
            if (d > 0 && cum_score < plan.crossover_threshold * 0.5) {
                break;
            }

            // Deduplicate existing (parent_id, tok) node in the tree.
            int32_t existing_id = -1;
            for (auto & node : plan.nodes) {
                if (node.parent_id == parent_id && node.token == tok) {
                    existing_id = static_cast<int32_t>(node.node_id);
                    if (src_conf > node.confidence) {
                        node.source     = cand.source;
                        node.confidence = src_conf;
                    }
                    node.cumulative_score = std::max(node.cumulative_score, cum_score);
                    break;
                }
            }

            if (existing_id >= 0) {
                parent_id = existing_id;
                continue;
            }

            if (plan.nodes.size() >= cfg.max_tree_nodes) {
                break;
            }
            if (cfg.max_branch_width > 0 && child_count[parent_id] >= cfg.max_branch_width) {
                break;
            }

            SpecTreeNode node;
            node.node_id          = static_cast<uint32_t>(plan.nodes.size());
            node.parent_id        = parent_id;
            node.token            = tok;
            node.depth            = static_cast<uint32_t>(d + 1);
            node.source           = cand.source;
            node.confidence       = src_conf;
            node.cumulative_score = cum_score;

            plan.nodes.push_back(node);
            ++child_count[parent_id];
            parent_id = static_cast<int32_t>(node.node_id);
        }

        if (plan.nodes.size() >= cfg.max_tree_nodes) {
            break;
        }
    }

    if (plan.nodes.empty()) {
        plan.speculation_enabled = false;
        plan.disable_reason      = "pruned_below_threshold";
    }

    return plan;
}

// ---------------------------------------------------------------------------
// whiflash_controller (token-level cross-paradigm routing)
// ---------------------------------------------------------------------------
whiflash_controller::whiflash_controller() : whiflash_controller(Config{}) {}

whiflash_controller::whiflash_controller(Config cfg) : cfg_(cfg) {}

void whiflash_controller::reset() noexcept {
    last_ = DraftParadigm::Autoregressive;
    started_ = false;
    ar_tokens_ = diffusion_tokens_ = switches_ = 0;
}

WhiFlashRouteDecision whiflash_controller::route(
        double ar_confidence,
        double diffusion_confidence,
        bool   ar_available,
        bool   diffusion_available) {
    WhiFlashRouteDecision decision;
    decision.ar_score = std::clamp(ar_confidence, 0.0, 1.0) + cfg_.ar_bias;
    decision.diffusion_score = std::clamp(diffusion_confidence, 0.0, 1.0) + cfg_.diffusion_bias;

    if (!ar_available && !diffusion_available) {
        decision.chosen = last_;
        decision.reason = "no drafter available; keeping the last choice";
        return decision;
    }
    if (!ar_available) {
        decision.chosen = DraftParadigm::Diffusion;
        decision.reason = "only the diffusion drafter is available";
    } else if (!diffusion_available) {
        decision.chosen = DraftParadigm::Autoregressive;
        decision.reason = "only the autoregressive drafter is available";
    } else {
        const double diff = decision.ar_score - decision.diffusion_score;
        const DraftParadigm preferred = diff >= 0.0
                ? DraftParadigm::Autoregressive : DraftParadigm::Diffusion;
        if (!started_ || preferred == last_ || std::fabs(diff) >= cfg_.switch_margin) {
            decision.chosen = preferred;
            decision.reason = preferred == DraftParadigm::Autoregressive
                    ? "autoregressive confidence wins"
                    : "diffusion confidence wins";
        } else {
            // Near-tie: hysteresis keeps the current paradigm to avoid flapping.
            decision.chosen = last_;
            decision.reason = "near-tie; hysteresis keeps the current paradigm";
        }
    }

    if (started_ && decision.chosen != last_) {
        decision.switched = true;
        ++switches_;
    }
    started_ = true;
    last_ = decision.chosen;
    if (decision.chosen == DraftParadigm::Autoregressive) ++ar_tokens_;
    else ++diffusion_tokens_;
    return decision;
}

// ---------------------------------------------------------------------------
// Nexus: intra-GPU prefill/decode disaggregation
// ---------------------------------------------------------------------------
double nexus_cost_model::estimate_prefill_ms(uint32_t tokens, uint32_t sm_share) const {
    if (tokens == 0 || sm_share == 0 || total_sms == 0) return 0.0;
    // More SMs shorten the phase; the work is spread over the share.
    return double(tokens) * prefill_ms_per_token_per_sm * double(total_sms) / double(sm_share);
}

double nexus_cost_model::estimate_decode_ms(uint32_t tokens, uint32_t sm_share) const {
    if (sm_share == 0 || total_sms == 0) return 0.0;
    if (tokens == 0) return 0.0;
    return decode_base_ms + double(tokens) * decode_ms_per_token_per_sm * double(total_sms) / double(sm_share);
}

nexus_cost_model::split nexus_cost_model::solve_split(
        uint32_t prefill_tokens, uint32_t decode_tokens, double decode_deadline_ms) const {
    split best;
    if (total_sms < 2) {
        return best;
    }
    double best_max = std::numeric_limits<double>::max();
    for (uint32_t prefill_sms = 1; prefill_sms < total_sms; ++prefill_sms) {
        const uint32_t decode_sms = total_sms - prefill_sms;
        const double p_ms = estimate_prefill_ms(prefill_tokens, prefill_sms);
        const double d_ms = estimate_decode_ms(decode_tokens, decode_sms);
        if (decode_deadline_ms > 0.0 && d_ms > decode_deadline_ms) {
            continue;
        }
        const double worst = std::max(p_ms, d_ms);
        if (worst < best_max) {
            best_max = worst;
            best.prefill_sms  = prefill_sms;
            best.prefill_ms   = p_ms;
            best.decode_ms    = d_ms;
            best.deadline_met = true;
        }
    }
    return best;
}

nexus_scheduler::nexus_scheduler(nexus_cost_model model) : model_(model) {}

void nexus_scheduler::enqueue(const nexus_request & request) {
    nexus_request copy = request;
    if (copy.id == 0) copy.id = next_id_++;
    copy.arrival_seq = next_seq_++;
    prefill_queue_.push_back(copy);
}

std::vector<uint64_t> nexus_scheduler::next_prefill(size_t max_batch) const {
    // Shortest prompt first; arrival order breaks ties.
    std::vector<nexus_request> ordered = prefill_queue_;
    std::stable_sort(ordered.begin(), ordered.end(), [](const nexus_request & a, const nexus_request & b) {
        return a.prompt_tokens < b.prompt_tokens;
    });
    std::vector<uint64_t> out;
    for (const auto & req : ordered) {
        if (out.size() >= max_batch) break;
        out.push_back(req.id);
    }
    return out;
}

std::vector<uint64_t> nexus_scheduler::next_decode(size_t max_batch) const {
    // FCFS: the decode queue keeps arrival order.
    std::vector<uint64_t> out;
    for (const auto & req : decode_queue_) {
        if (out.size() >= max_batch) break;
        out.push_back(req.id);
    }
    return out;
}

bool nexus_scheduler::mark_prefilled(uint64_t id) {
    auto it = std::find_if(prefill_queue_.begin(), prefill_queue_.end(),
            [id](const nexus_request & r) { return r.id == id; });
    if (it == prefill_queue_.end()) return false;
    nexus_request req = *it;
    prefill_queue_.erase(it);
    decode_queue_.push_back(req);
    return true;
}

bool nexus_scheduler::mark_decoded(uint64_t id) {
    auto it = std::find_if(decode_queue_.begin(), decode_queue_.end(),
            [id](const nexus_request & r) { return r.id == id; });
    if (it == decode_queue_.end()) return false;
    decode_queue_.erase(it);
    return true;
}

// ---------------------------------------------------------------------------
// knapspec_layer_selector
// ---------------------------------------------------------------------------

KnapSpecResult knapspec_layer_selector::select(
        const std::vector<LayerSpecProfile> & layers,
        double latency_budget_ms,
        uint32_t max_kept_layers,
        uint32_t cost_scale_units) const {
    KnapSpecResult res;
    const size_t n = layers.size();
    res.keep_mask.assign(n, false);
    if (n == 0) {
        return res;
    }

    const double budget_ms = std::max(0.0, latency_budget_ms);
    uint32_t must_count = 0;
    double must_lat = 0.0;
    double must_imp = 0.0;
    std::vector<size_t> opt_indices;
    opt_indices.reserve(n);

    for (size_t i = 0; i < n; ++i) {
        const double lat = std::max(0.0, layers[i].attn_ms) + std::max(0.0, layers[i].mlp_ms);
        if (layers[i].must_keep) {
            res.keep_mask[i] = true;
            ++must_count;
            must_lat += lat;
            must_imp += layers[i].importance_score;
        } else {
            opt_indices.push_back(i);
        }
    }

    if (must_lat > budget_ms + 1e-9 || must_count > max_kept_layers) {
        res.within_budget    = false;
        res.kept_count       = must_count;
        res.total_latency_ms = must_lat;
        res.total_importance = must_imp;
        for (size_t i = 0; i < n; ++i) {
            if (res.keep_mask[i]) {
                res.kept_layers.push_back(layers[i].layer_index);
            }
        }
        return res;
    }

    const double rem_budget_ms = std::max(0.0, budget_ms - must_lat);
    const uint32_t rem_max_k = (max_kept_layers == UINT32_MAX)
            ? static_cast<uint32_t>(opt_indices.size())
            : std::min<uint32_t>(max_kept_layers - must_count, static_cast<uint32_t>(opt_indices.size()));

    if (!opt_indices.empty() && rem_max_k > 0) {
        double scale = static_cast<double>(std::max<uint32_t>(cost_scale_units, 1U));
        uint32_t cap = static_cast<uint32_t>(std::floor(rem_budget_ms * scale + 1e-9));
        constexpr uint32_t kMaxDpCap = 4096U;
        if (cap > kMaxDpCap && rem_budget_ms > 0.0) {
            scale = static_cast<double>(kMaxDpCap) / rem_budget_ms;
            cap   = kMaxDpCap;
        }

        const size_t m = opt_indices.size();
        const size_t max_k = rem_max_k;
        const size_t w_stride = static_cast<size_t>(cap) + 1;
        const double neg_inf = -1e30;

        // 2D DP over (items_used_k, quantized_latency_w) with backtracking table.
        std::vector<double> dp((max_k + 1) * w_stride, neg_inf);
        dp[0] = 0.0;

        std::vector<uint8_t> take(m * (max_k + 1) * w_stride, 0);

        for (size_t idx = 0; idx < m; ++idx) {
            const size_t orig = opt_indices[idx];
            const double lat  = std::max(0.0, layers[orig].attn_ms) + std::max(0.0, layers[orig].mlp_ms);
            const double imp  = layers[orig].importance_score;
            const uint32_t w  = static_cast<uint32_t>(std::ceil(lat * scale - 1e-12));
            if (w > cap) {
                continue;
            }
            for (size_t k = std::min(max_k, idx + 1); k >= 1; --k) {
                for (uint32_t c = cap; c >= w; --c) {
                    const double prev = dp[(k - 1) * w_stride + (c - w)];
                    if (prev <= neg_inf * 0.5) {
                        if (c == w) {
                            break;
                        }
                        continue;
                    }
                    const double cand_val = prev + imp;
                    double & cur = dp[k * w_stride + c];
                    if (cand_val > cur) {
                        cur = cand_val;
                        take[(idx * (max_k + 1) + k) * w_stride + c] = 1;
                    }
                    if (c == w) {
                        break;
                    }
                }
            }
        }

        double best_val = 0.0;
        size_t best_k   = 0;
        uint32_t best_c = 0;
        for (size_t k = 0; k <= max_k; ++k) {
            for (uint32_t c = 0; c <= cap; ++c) {
                const double val = dp[k * w_stride + c];
                if (val > best_val) {
                    best_val = val;
                    best_k   = k;
                    best_c   = c;
                }
            }
        }

        size_t cur_k = best_k;
        uint32_t cur_c = best_c;
        for (size_t idx = m; idx > 0 && cur_k > 0; --idx) {
            const size_t item = idx - 1;
            if (take[(item * (max_k + 1) + cur_k) * w_stride + cur_c]) {
                const size_t orig = opt_indices[item];
                const double lat  = std::max(0.0, layers[orig].attn_ms) + std::max(0.0, layers[orig].mlp_ms);
                const uint32_t w  = static_cast<uint32_t>(std::ceil(lat * scale - 1e-12));
                res.keep_mask[orig] = true;
                --cur_k;
                cur_c -= w;
            }
        }
    }

    for (size_t i = 0; i < n; ++i) {
        if (res.keep_mask[i]) {
            const double lat = std::max(0.0, layers[i].attn_ms) + std::max(0.0, layers[i].mlp_ms);
            ++res.kept_count;
            res.total_latency_ms += lat;
            res.total_importance += layers[i].importance_score;
            res.kept_layers.push_back(layers[i].layer_index);
        }
    }
    res.within_budget = (res.total_latency_ms <= budget_ms + 1e-6) && (res.kept_count <= max_kept_layers);
    return res;
}

// ---------------------------------------------------------------------------
// nanospec_vocab_builder
// ---------------------------------------------------------------------------

std::vector<int32_t> nanospec_vocab_builder::build_active_vocab(
        const std::vector<int32_t> & recent_tokens,
        const std::vector<std::pair<int32_t, float>> & top_logits,
        const std::vector<int32_t> & pinned_tokens,
        const NanoSpecConfig & cfg) {
    const size_t hard_cap = std::min(cfg.max_vocab, kMaxNanoSpecVocab);
    if (hard_cap == 0) {
        return {};
    }

    std::vector<int32_t> out;
    out.reserve(hard_cap);
    std::unordered_set<int32_t> seen;
    seen.reserve(hard_cap * 2);

    const auto try_add = [&](int32_t tok) {
        if (out.size() >= hard_cap) {
            return;
        }
        if (tok < 0) {
            return;
        }
        if (cfg.n_vocab > 0 && static_cast<uint32_t>(tok) >= cfg.n_vocab) {
            return;
        }
        if (seen.insert(tok).second) {
            out.push_back(tok);
        }
    };

    for (int32_t tok : pinned_tokens) {
        try_add(tok);
    }

    // Add recent window tokens from most recent backwards.
    const size_t recent_take = std::min(recent_tokens.size(), cfg.recent_window_cap);
    for (size_t i = 0; i < recent_take && out.size() < hard_cap; ++i) {
        try_add(recent_tokens[recent_tokens.size() - 1 - i]);
    }

    // Sort top logits descending deterministically by (logit desc, token_id asc).
    std::vector<std::pair<int32_t, float>> sorted_logits = top_logits;
    std::sort(sorted_logits.begin(), sorted_logits.end(),
              [](const std::pair<int32_t, float> & a, const std::pair<int32_t, float> & b) {
                  if (a.second != b.second) {
                      return a.second > b.second;
                  }
                  return a.first < b.first;
              });

    const size_t logit_take = std::min(sorted_logits.size(), cfg.top_logit_cap);
    for (size_t i = 0; i < logit_take && out.size() < hard_cap; ++i) {
        try_add(sorted_logits[i].first);
    }

    return out;
}

std::vector<int32_t> nanospec_vocab_builder::build_active_vocab_from_dense(
        const std::vector<int32_t> & recent_tokens,
        const std::vector<float> & dense_logits,
        const std::vector<int32_t> & pinned_tokens,
        const NanoSpecConfig & cfg) {
    NanoSpecConfig effective = cfg;
    if (effective.n_vocab == 0 && !dense_logits.empty()) {
        effective.n_vocab = static_cast<uint32_t>(dense_logits.size());
    }
    const size_t k = std::min({dense_logits.size(), effective.top_logit_cap, kMaxNanoSpecVocab});
    std::vector<std::pair<int32_t, float>> pairs;
    pairs.reserve(dense_logits.size());
    for (size_t i = 0; i < dense_logits.size(); ++i) {
        pairs.emplace_back(static_cast<int32_t>(i), dense_logits[i]);
    }
    if (k < pairs.size()) {
        std::partial_sort(pairs.begin(), pairs.begin() + static_cast<ptrdiff_t>(k), pairs.end(),
                          [](const auto & a, const auto & b) {
                              if (a.second != b.second) {
                                  return a.second > b.second;
                              }
                              return a.first < b.first;
                          });
        pairs.resize(k);
    }
    return build_active_vocab(recent_tokens, pairs, pinned_tokens, effective);
}

// ---------------------------------------------------------------------------
// spork_tool_prefill_tracker
// ---------------------------------------------------------------------------

spork_tool_prefill_tracker::spork_tool_prefill_tracker(size_t max_entries)
    : max_entries_(std::max<size_t>(max_entries, 1)) {
}

void spork_tool_prefill_tracker::register_speculation(
        const std::string & call_id,
        const std::string & tool_name,
        const std::string & envelope_bytes,
        const std::string & expected_ack_bytes,
        std::vector<int32_t> prefilled_tokens,
        uint64_t kv_state_id) {
    if (call_id.empty()) {
        return;
    }
    if (entries_.find(call_id) == entries_.end()) {
        while (entries_.size() >= max_entries_ && !insertion_order_.empty()) {
            const std::string oldest = insertion_order_.front();
            insertion_order_.erase(insertion_order_.begin());
            entries_.erase(oldest);
        }
        insertion_order_.push_back(call_id);
    }
    Entry e;
    e.call_id             = call_id;
    e.tool_name           = tool_name;
    e.envelope_sha256     = hash_sha256_hex(envelope_bytes.data(), envelope_bytes.size());
    e.expected_ack_sha256 = hash_sha256_hex(expected_ack_bytes.data(), expected_ack_bytes.size());
    e.prefilled_tokens    = std::move(prefilled_tokens);
    e.kv_state_id         = kv_state_id;
    entries_[call_id]     = std::move(e);
}

SporkCommitResult spork_tool_prefill_tracker::try_commit(
        const std::string & call_id,
        const std::string & actual_envelope_bytes,
        const std::string & actual_ack_bytes) {
    SporkCommitResult res;
    auto it = entries_.find(call_id);
    if (it == entries_.end()) {
        res.committed = false;
        res.reason    = "missing_speculation_entry";
        return res;
    }

    const std::string env_hash = hash_sha256_hex(actual_envelope_bytes.data(), actual_envelope_bytes.size());
    const std::string ack_hash = hash_sha256_hex(actual_ack_bytes.data(), actual_ack_bytes.size());

    if (env_hash != it->second.envelope_sha256) {
        entries_.erase(it);
        res.committed = false;
        res.reason    = "envelope_mismatch_discarded";
        return res;
    }
    if (ack_hash != it->second.expected_ack_sha256) {
        entries_.erase(it);
        res.committed = false;
        res.reason    = "ack_mismatch_discarded";
        return res;
    }

    res.committed        = true;
    res.prefilled_tokens = std::move(it->second.prefilled_tokens);
    res.kv_state_id      = it->second.kv_state_id;
    res.reason           = "byte_exact_commit";
    entries_.erase(it);
    return res;
}

bool spork_tool_prefill_tracker::contains(const std::string & call_id) const {
    return entries_.find(call_id) != entries_.end();
}

void spork_tool_prefill_tracker::clear() noexcept {
    entries_.clear();
    insertion_order_.clear();
}

// ---------------------------------------------------------------------------
// WhiFlash & FLy Loose Accept & Entropy Probe & Nexus
// ---------------------------------------------------------------------------

WhiFlashWindow compute_whiflash_window(
        double recent_accept_rate,
        double host_queue_slack_ms,
        const WhiFlashConfig & cfg) {
    WhiFlashWindow win;
    if (recent_accept_rate <= 0.10 || cfg.max_overlap_tokens == 0) {
        return win;
    }
    const double cpu_per_tok = std::max(0.05, cfg.cpu_draft_ms_per_token);
    const uint32_t slack_cap = host_queue_slack_ms > 0.0
            ? static_cast<uint32_t>(std::floor(host_queue_slack_ms / cpu_per_tok))
            : cfg.min_overlap_tokens;
    const uint32_t scaled = static_cast<uint32_t>(std::lround(
            cfg.min_overlap_tokens +
            std::clamp(recent_accept_rate, 0.0, 1.0) *
                    (cfg.max_overlap_tokens - cfg.min_overlap_tokens)));
    win.draft_tokens    = std::clamp(std::min(scaled, std::max(cfg.min_overlap_tokens, slack_cap)),
                                     cfg.min_overlap_tokens,
                                     cfg.max_overlap_tokens);
    win.async_lookahead = std::max<uint32_t>(1U, win.draft_tokens / 2U);
    win.overlap_enabled = host_queue_slack_ms >= cpu_per_tok;
    return win;
}

loose_accept_filter::loose_accept_filter(LooseAcceptConfig cfg)
    : cfg_(cfg) {
}

LooseAcceptDecision loose_accept_filter::evaluate(
        int32_t draft_token,
        int32_t target_best_token,
        double target_prob_for_draft,
        double target_best_prob,
        double draft_prob) const {
    LooseAcceptDecision d;
    if (draft_token == target_best_token) {
        d.accepted        = true;
        d.loose_gate_used = false;
        d.ratio           = 1.0;
        d.reason          = "exact_token_match";
        return d;
    }
    if (!cfg_.enabled) {
        d.accepted        = false;
        d.loose_gate_used = false;
        d.reason          = "loose_accept_disabled";
        return d;
    }

    const double eps = 1e-9;
    d.ratio = target_prob_for_draft / std::max(draft_prob, eps);
    const double gap = target_best_prob - target_prob_for_draft;

    if (target_prob_for_draft >= cfg_.min_target_prob &&
        d.ratio >= cfg_.min_prob_ratio &&
        gap <= cfg_.max_prob_gap) {
        d.accepted        = true;
        d.loose_gate_used = true;
        d.reason          = "loose_near_miss_accepted";
    } else {
        d.accepted        = false;
        d.loose_gate_used = true;
        d.reason          = "loose_near_miss_rejected";
    }
    return d;
}

EntropyProbeResult entropy_uncertainty_probe::evaluate(
        const std::vector<float> & logits,
        ProbeTokenCategory category,
        const EntropyProbeConfig & cfg) {
    EntropyProbeResult res;
    res.sensitive_token = (category != ProbeTokenCategory::General);

    if (logits.empty()) {
        res.trigger_rollback       = res.sensitive_token;
        res.trigger_archive_search = res.sensitive_token;
        res.reason                 = "empty_logits";
        return res;
    }

    const size_t k = std::min(logits.size(), std::max<size_t>(cfg.top_k, 1));
    std::vector<float> top_vals = logits;
    if (k < top_vals.size()) {
        std::nth_element(top_vals.begin(), top_vals.begin() + static_cast<ptrdiff_t>(k), top_vals.end(), std::greater<float>());
        top_vals.resize(k);
    }
    std::sort(top_vals.begin(), top_vals.end(), std::greater<float>());

    const float max_logit = top_vals[0];
    double sum_exp = 0.0;
    std::vector<double> probs(k, 0.0);
    for (size_t i = 0; i < k; ++i) {
        probs[i] = std::exp(static_cast<double>(top_vals[i] - max_logit));
        sum_exp += probs[i];
    }
    if (sum_exp <= 0.0) {
        sum_exp = 1.0;
    }

    double entropy_nats = 0.0;
    for (size_t i = 0; i < k; ++i) {
        probs[i] /= sum_exp;
        if (probs[i] > 1e-15) {
            entropy_nats -= probs[i] * std::log(probs[i]);
        }
    }

    res.entropy_nats = entropy_nats;
    res.entropy_bits = entropy_nats / std::log(2.0);
    res.top1_prob    = probs[0];

    const double threshold = res.sensitive_token ? cfg.sensitive_threshold_nats : cfg.general_threshold_nats;
    if (res.sensitive_token && entropy_nats > threshold) {
        res.trigger_rollback       = true;
        res.trigger_archive_search = true;
        res.reason                 = "sensitive_token_high_entropy_rollback_archive_search";
    } else if (entropy_nats > threshold) {
        res.trigger_rollback       = true;
        res.trigger_archive_search = false;
        res.reason                 = "general_high_entropy_rollback";
    } else {
        res.reason = "confident_distribution";
    }
    return res;
}

nlohmann::json NexusPlanSummary::to_json() const {
    return nlohmann::json{
        {"recommended_draft_len", recommended_draft_len},
        {"whiflash_draft_tokens", whiflash.draft_tokens},
        {"whiflash_async_lookahead", whiflash.async_lookahead},
        {"whiflash_overlap_enabled", whiflash.overlap_enabled},
        {"loose_accept_enabled", loose_accept_enabled},
        {"tree", tree.to_json()},
    };
}

nexus_spec_coordinator::nexus_spec_coordinator(
        SssdConfig sssd_cfg,
        TreePlannerConfig tree_cfg,
        WhiFlashConfig whiflash_cfg,
        LooseAcceptConfig loose_cfg)
    : sssd_cfg_(sssd_cfg)
    , tree_cfg_(tree_cfg)
    , whiflash_cfg_(whiflash_cfg)
    , sssd_(sssd_cfg)
    , loose_filter_(loose_cfg) {
}

void nexus_spec_coordinator::index_corpus(
        const std::vector<int32_t> & prompt_tokens,
        const std::vector<int32_t> & self_output_tokens,
        const std::vector<int32_t> & archived_tokens,
        uint32_t n_vocab) {
    sssd_.build(prompt_tokens, self_output_tokens, archived_tokens, n_vocab);
}

NexusPlanSummary nexus_spec_coordinator::plan_step(
        const std::vector<int32_t> & query,
        double recent_accept_rate,
        double pending_cost_ms,
        uint32_t ctx_depth,
        double host_queue_slack_ms,
        const std::vector<DraftCandidate> & extra_candidates) const {
    NexusPlanSummary summary;
    summary.recommended_draft_len = sssd_.compute_draft_len(recent_accept_rate, pending_cost_ms, ctx_depth);
    summary.whiflash              = compute_whiflash_window(recent_accept_rate, host_queue_slack_ms, whiflash_cfg_);
    summary.loose_accept_enabled  = loose_filter_.is_enabled();

    std::vector<DraftCandidate> all_cands = extra_candidates;
    if (summary.recommended_draft_len > 0) {
        const auto sssd_res = sssd_.draft_detailed(query, summary.recommended_draft_len, true);
        if (!sssd_res.tokens.empty()) {
            DraftCandidate c;
            c.source               = DraftSource::SssdSuffix;
            c.tokens               = sssd_res.tokens;
            c.expected_accept_rate = std::max(recent_accept_rate, 0.65);
            all_cands.push_back(std::move(c));
        }
    }

    summary.tree = tree_planner_.build_tree(all_cands, tree_cfg_);
    return summary;
}

// ---------------------------------------------------------------------------
// RadixPrefixIndex
// ---------------------------------------------------------------------------

RadixPrefixIndex::RadixPrefixIndex() {
    nodes_[0] = Node{};
}

std::string RadixPrefixIndex::hash_token_chunk(const int32_t * data, size_t count) {
    return hash_sha256_hex(data, count * sizeof(int32_t));
}

std::string RadixPrefixIndex::make_branch_key(const std::string & chat_id, const std::string & branch_id) {
    return chat_id + "\x1f" + branch_id;
}

std::string RadixPrefixIndex::child_key(const std::string & scope, const std::string & chunk_sha256) {
    return scope + "\x1f" + chunk_sha256;
}

void RadixPrefixIndex::erase_subtree(uint64_t node_id) {
    std::vector<uint64_t> stack{node_id};
    while (!stack.empty()) {
        const uint64_t id = stack.back();
        stack.pop_back();
        auto node = nodes_.find(id);
        if (node == nodes_.end()) continue;
        for (const auto & kv : node->second.children) {
            stack.push_back(kv.second);
        }
        nodes_.erase(node);
    }
}

void RadixPrefixIndex::decay_path(const BranchRecord & record) {
    uint64_t cur = 0;
    const size_t step = std::max<size_t>(record.chunk_size, 1);
    for (size_t off = 0; off < record.tokens.size(); off += step) {
        const size_t len = std::min(step, record.tokens.size() - off);
        const std::string key = child_key(record.scope, hash_token_chunk(record.tokens.data() + off, len));
        auto parent = nodes_.find(cur);
        if (parent == nodes_.end()) return;
        auto child = parent->second.children.find(key);
        if (child == parent->second.children.end()) return;
        const uint64_t child_id = child->second;
        auto node = nodes_.find(child_id);
        if (node == nodes_.end()) return;
        if (node->second.refs > 0) --node->second.refs;
        if (node->second.refs == 0) {
            parent->second.children.erase(child);
            erase_subtree(child_id);
            return;
        }
        cur = child_id;
    }
}

uint64_t RadixPrefixIndex::register_branch(
        const std::string & chat_id,
        const std::string & branch_id,
        const std::vector<int32_t> & tokens,
        size_t chunk_size,
        const std::string & scope) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    const size_t step = std::max<size_t>(chunk_size, 1);
    std::vector<int32_t> bounded(tokens.begin(),
            tokens.begin() + static_cast<ptrdiff_t>(std::min(tokens.size(), max_branch_tokens)));

    const std::string bkey = make_branch_key(chat_id, branch_id);
    auto existing = branches_.find(bkey);
    if (existing != branches_.end()) {
        decay_path(existing->second);
        branches_.erase(existing);
    }

    uint64_t cur = 0;
    for (size_t off = 0; off < bounded.size(); off += step) {
        const size_t len = std::min(step, bounded.size() - off);
        const std::string hash = hash_token_chunk(bounded.data() + off, len);
        const std::string key = child_key(scope, hash);
        auto & children = nodes_[cur].children;
        auto it = children.find(key);
        if (it != children.end()) {
            cur = it->second;
            auto node = nodes_.find(cur);
            if (node != nodes_.end()) ++node->second.refs;
            continue;
        }

        Node child;
        child.node_id         = next_node_id_++;
        child.parent_id       = cur;
        child.chunk_sha256    = hash;
        child.scope           = scope;
        child.chunk_tokens.assign(bounded.begin() + static_cast<ptrdiff_t>(off),
                                  bounded.begin() + static_cast<ptrdiff_t>(off + len));
        child.owner_chat_id   = chat_id;
        child.owner_branch_id = branch_id;
        child.refs            = 1;

        const uint64_t new_id = child.node_id;
        children.emplace(key, new_id);
        nodes_.emplace(new_id, std::move(child));
        cur = new_id;
    }

    BranchRecord record;
    record.chat_id   = chat_id;
    record.branch_id = branch_id;
    record.scope     = scope;
    record.head_node = cur;
    record.last_used = ++clock_;
    record.chunk_size = step;
    record.tokens    = std::move(bounded);
    branches_[bkey]  = std::move(record);
    evict_lru();
    return cur;
}

PrefixLookupResult RadixPrefixIndex::longest_shared_prefix(
        const std::vector<int32_t> & tokens,
        size_t chunk_size,
        const std::string & scope) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    PrefixLookupResult res;
    if (tokens.empty()) {
        return res;
    }

    const size_t step = std::max<size_t>(chunk_size, 1);
    uint64_t cur = 0;
    size_t off = 0;

    while (off < tokens.size()) {
        const size_t len = std::min(step, tokens.size() - off);
        const std::string hash = hash_token_chunk(tokens.data() + off, len);

        auto parent = nodes_.find(cur);
        if (parent == nodes_.end()) break;
        auto it = parent->second.children.find(child_key(scope, hash));
        if (it != parent->second.children.end()) {
            cur = it->second;
            auto node = nodes_.find(cur);
            if (node == nodes_.end()) break;
            res.matched_tokens += len;
            ++res.matched_chunks;
            res.node_id           = cur;
            res.matched_chat_id   = node->second.owner_chat_id;
            res.matched_branch_id = node->second.owner_branch_id;
            off += len;
            continue;
        }

        // Check partial token prefix match against same-scope children at the
        // divergence point.
        size_t best_partial = 0;
        uint64_t best_child = 0;
        for (const auto & kv : parent->second.children) {
            auto child = nodes_.find(kv.second);
            if (child == nodes_.end() || child->second.scope != scope) continue;
            size_t p = 0;
            const size_t max_p = std::min(len, child->second.chunk_tokens.size());
            while (p < max_p && child->second.chunk_tokens[p] == tokens[off + p]) {
                ++p;
            }
            if (p > best_partial) {
                best_partial = p;
                best_child   = kv.second;
            }
        }
        if (best_partial > 0) {
            auto child = nodes_.find(best_child);
            res.matched_tokens += best_partial;
            res.node_id           = best_child;
            res.matched_chat_id   = child->second.owner_chat_id;
            res.matched_branch_id = child->second.owner_branch_id;
        }
        break;
    }

    if (res.matched_tokens > 0) {
        auto record = branches_.find(make_branch_key(res.matched_chat_id, res.matched_branch_id));
        if (record != branches_.end()) {
            record->second.last_used = ++clock_;
        }
    }
    if (res.matched_tokens < tokens.size()) {
        res.delta_suffix.assign(
                tokens.begin() + static_cast<ptrdiff_t>(res.matched_tokens),
                tokens.end());
    }
    return res;
}

bool RadixPrefixIndex::evict_branch(const std::string & chat_id, const std::string & branch_id) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    auto it = branches_.find(make_branch_key(chat_id, branch_id));
    if (it == branches_.end()) {
        return false;
    }
    decay_path(it->second);
    branches_.erase(it);
    return true;
}

size_t RadixPrefixIndex::evict_lru(size_t max_branches, size_t max_nodes) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    size_t evicted = 0;
    while ((branches_.size() > max_branches || nodes_.size() > max_nodes) && !branches_.empty()) {
        auto oldest = branches_.begin();
        for (auto it = branches_.begin(); it != branches_.end(); ++it) {
            if (it->second.last_used < oldest->second.last_used) {
                oldest = it;
            }
        }
        decay_path(oldest->second);
        branches_.erase(oldest);
        ++evicted;
    }
    return evicted;
}

std::string RadixPrefixIndex::serialize(std::string * error) const {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    nlohmann::json records = nlohmann::json::array();
    for (const auto & kv : branches_) {
        const auto & r = kv.second;
        nlohmann::json tokens = nlohmann::json::array();
        for (int32_t t : r.tokens) {
            tokens.push_back(t);
        }
        records.push_back({
            {"chat_id", r.chat_id},
            {"branch_id", r.branch_id},
            {"scope", r.scope},
            {"last_used", r.last_used},
            {"chunk_size", r.chunk_size},
            {"tokens", std::move(tokens)},
        });
    }
    const std::string body = records.dump();
    if (error) error->clear();
    return nlohmann::json({
        {"schema", 1},
        {"sha256", hash_sha256_hex(body.data(), body.size())},
        {"branches", std::move(records)},
    }).dump();
}

bool RadixPrefixIndex::deserialize(const std::string & payload, std::string * error) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    try {
        const auto root = nlohmann::json::parse(payload);
        if (root.value("schema", 0) != 1) {
            if (error) *error = "unsupported radix index schema";
            return false;
        }
        const auto & records = root.at("branches");
        if (!records.is_array()) {
            if (error) *error = "radix index branches is not an array";
            return false;
        }
        const std::string body = records.dump();
        const std::string expected = root.value("sha256", std::string());
        if (expected != hash_sha256_hex(body.data(), body.size())) {
            if (error) *error = "radix index checksum mismatch";
            return false;
        }

        nodes_.clear();
        nodes_[0] = Node{};
        branches_.clear();
        next_node_id_ = 1;
        clock_ = 0;

        for (const auto & r : records) {
            if (!r.is_object()) {
                if (error) *error = "radix index record is not an object";
                return false;
            }
            const std::string chat   = r.value("chat_id", std::string());
            const std::string branch = r.value("branch_id", std::string());
            const std::string scope  = r.value("scope", std::string());
            if (chat.empty() || branch.empty()) {
                if (error) *error = "radix index record has an empty identity";
                return false;
            }
            const size_t chunk = r.value("chunk_size", default_chunk_size);
            if (chunk == 0 || chunk > 4096) {
                if (error) *error = "radix index record chunk size is out of bounds";
                return false;
            }
            const auto & arr = r.at("tokens");
            if (!arr.is_array() || arr.size() > max_branch_tokens) {
                if (error) *error = "radix index record tokens are out of bounds";
                return false;
            }
            std::vector<int32_t> tokens;
            tokens.reserve(arr.size());
            for (const auto & t : arr) {
                if (!t.is_number_integer()) {
                    if (error) *error = "radix index token is not an integer";
                    return false;
                }
                tokens.push_back(t.get<int32_t>());
            }
            register_branch(chat, branch, tokens, chunk, scope);
            auto stored = branches_.find(make_branch_key(chat, branch));
            if (stored != branches_.end()) {
                stored->second.last_used = r.value("last_used", int64_t(0));
            }
        }
        evict_lru();
        if (error) error->clear();
        return true;
    } catch (const std::exception & e) {
        if (error) *error = e.what();
        return false;
    }
}

bool RadixPrefixIndex::save(const std::string & path, std::string * error) const {
    const std::string payload = serialize(error);
    const std::filesystem::path target = std::filesystem::u8path(path);
    std::error_code ec;
    if (target.has_parent_path()) {
        std::filesystem::create_directories(target.parent_path(), ec);
    }
    const std::string temp = target.string() + ".tmp";
    {
        std::ofstream out(temp, std::ios::binary | std::ios::trunc);
        if (!out) {
            if (error) *error = "radix index temp file cannot be opened";
            return false;
        }
        out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
        out.flush();
        if (!out) {
            if (error) *error = "radix index temp file write failed";
            return false;
        }
    }
#if defined(_WIN32)
    if (!MoveFileExA(temp.c_str(), target.string().c_str(),
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        if (error) *error = "radix index publication failed";
        return false;
    }
#else
    std::filesystem::rename(temp, target, ec);
    if (ec) {
        if (error) *error = ec.message();
        return false;
    }
#endif
    return true;
}

bool RadixPrefixIndex::load(const std::string & path, std::string * error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        if (error) *error = "radix index file is unavailable";
        return false;
    }
    std::string payload;
    char buffer[65536];
    while (in) {
        in.read(buffer, sizeof(buffer));
        payload.append(buffer, static_cast<size_t>(in.gcount()));
        if (payload.size() > 64u * 1024u * 1024u) {
            if (error) *error = "radix index file exceeds the bound";
            return false;
        }
    }
    return deserialize(payload, error);
}

size_t RadixPrefixIndex::node_count() const {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    return nodes_.size();
}

size_t RadixPrefixIndex::branch_count() const {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    return branches_.size();
}

std::vector<PrefixBranchSummary> RadixPrefixIndex::branch_snapshot() const {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    std::vector<PrefixBranchSummary> out;
    out.reserve(branches_.size());
    for (const auto & kv : branches_) {
        out.push_back({kv.second.chat_id, kv.second.branch_id, kv.second.scope,
                kv.second.tokens.size(), kv.second.last_used});
    }
    return out;
}

// ---------------------------------------------------------------------------
// ColdTierCompressor
// ---------------------------------------------------------------------------

namespace {
constexpr std::array<uint8_t, 8> kColdMagic = {'C', 'O', 'L', 'D', '_', 'M', 'Z', '1'};
constexpr size_t kColdHeaderBytes = 8 + 8 + 8 + 32; // 56 bytes
} // namespace

bool ColdTierCompressor::compress(
        const std::vector<uint8_t> & input,
        std::vector<uint8_t> & out_blob,
        ColdTierStats * stats,
        int level) {
    const auto sha = hash_sha256(input.data(), input.size());
    const mz_ulong src_len = static_cast<mz_ulong>(input.size());
    mz_ulong dst_cap = mz_compressBound(src_len);
    if (dst_cap == 0) {
        dst_cap = 16;
    }

    out_blob.resize(kColdHeaderBytes + static_cast<size_t>(dst_cap));
    mz_ulong dst_len = dst_cap;
    const unsigned char * src_ptr = input.empty()
            ? reinterpret_cast<const unsigned char *>("")
            : input.data();

    const int rc = mz_compress2(
            out_blob.data() + kColdHeaderBytes,
            &dst_len,
            src_ptr,
            src_len,
            level);
    if (rc != MZ_OK) {
        out_blob.clear();
        return false;
    }

    out_blob.resize(kColdHeaderBytes + static_cast<size_t>(dst_len));
    std::memcpy(out_blob.data(), kColdMagic.data(), kColdMagic.size());
    write_u64_le(out_blob.data() + 8, static_cast<uint64_t>(input.size()));
    write_u64_le(out_blob.data() + 16, static_cast<uint64_t>(dst_len));
    std::memcpy(out_blob.data() + 24, sha.data(), sha.size());

    if (stats) {
        stats->uncompressed_bytes = static_cast<uint64_t>(input.size());
        stats->compressed_bytes   = static_cast<uint64_t>(out_blob.size());
        stats->sha256_hex         = hash_sha256_hex(input.data(), input.size());
    }
    return true;
}

bool ColdTierCompressor::decompress(
        const std::vector<uint8_t> & blob,
        std::vector<uint8_t> & out_data,
        std::string & error) {
    out_data.clear();
    if (blob.size() < kColdHeaderBytes) {
        error = "cold_blob_truncated_header";
        return false;
    }
    if (std::memcmp(blob.data(), kColdMagic.data(), kColdMagic.size()) != 0) {
        error = "cold_blob_bad_magic";
        return false;
    }

    const uint64_t uncomp_size = read_u64_le(blob.data() + 8);
    const uint64_t comp_size   = read_u64_le(blob.data() + 16);
    if (comp_size != blob.size() - kColdHeaderBytes) {
        error = "cold_blob_size_mismatch";
        return false;
    }
    if (uncomp_size > static_cast<uint64_t>((std::numeric_limits<mz_ulong>::max)())) {
        error = "cold_blob_uncompressed_overflow";
        return false;
    }

    out_data.resize(static_cast<size_t>(uncomp_size));
    mz_ulong actual_uncomp = static_cast<mz_ulong>(uncomp_size);
    unsigned char empty_dummy = 0;
    unsigned char * dst_ptr = out_data.empty() ? &empty_dummy : out_data.data();

    const int rc = mz_uncompress(
            dst_ptr,
            &actual_uncomp,
            blob.data() + kColdHeaderBytes,
            static_cast<mz_ulong>(comp_size));
    if (rc != MZ_OK || static_cast<uint64_t>(actual_uncomp) != uncomp_size) {
        out_data.clear();
        error = "cold_blob_inflate_failed";
        return false;
    }

    const auto actual_sha = hash_sha256(out_data.data(), out_data.size());
    if (std::memcmp(actual_sha.data(), blob.data() + 24, 32) != 0) {
        out_data.clear();
        error = "cold_blob_sha256_tamper_detected";
        return false;
    }

    error.clear();
    return true;
}

// ---------------------------------------------------------------------------
// LogitFingerprintVerifier
// ---------------------------------------------------------------------------

LogitFingerprint LogitFingerprintVerifier::compute_fingerprint(
        uint64_t probe_position,
        const std::vector<float> & logits,
        uint32_t top_k,
        float bin_width) {
    std::vector<std::pair<int32_t, float>> pairs;
    pairs.reserve(logits.size());
    for (size_t i = 0; i < logits.size(); ++i) {
        pairs.emplace_back(static_cast<int32_t>(i), logits[i]);
    }
    return compute_fingerprint_topk(probe_position, std::move(pairs), top_k, bin_width);
}

LogitFingerprint LogitFingerprintVerifier::compute_fingerprint_topk(
        uint64_t probe_position,
        std::vector<std::pair<int32_t, float>> top_k_logits,
        uint32_t top_k,
        float bin_width) {
    LogitFingerprint fp;
    fp.probe_position = probe_position;
    fp.bin_width      = (bin_width > 0.0f) ? bin_width : 1e-3f;
    if (!std::isfinite(bin_width) || top_k == 0 || top_k_logits.empty() ||
            std::any_of(top_k_logits.begin(), top_k_logits.end(), [](const auto & entry) {
                return entry.first < 0 || !std::isfinite(entry.second);
            })) {
        return fp;
    }

    std::sort(top_k_logits.begin(), top_k_logits.end(),
              [](const std::pair<int32_t, float> & a, const std::pair<int32_t, float> & b) {
                  if (a.second != b.second) {
                      return a.second > b.second;
                  }
                  return a.first < b.first;
              });

    const size_t limit = std::min<size_t>(top_k_logits.size(), top_k);
    fp.top_k = static_cast<uint32_t>(limit);
    fp.top_entries.reserve(limit);

    std::vector<uint8_t> hash_buf;
    hash_buf.reserve(8 + limit * 8);
    hash_buf.resize(8);
    write_u64_le(hash_buf.data(), probe_position);

    std::unordered_set<int32_t> selected;
    selected.reserve(limit);
    for (size_t i = 0; i < limit; ++i) {
        const int32_t tok = top_k_logits[i].first;
        const float val   = top_k_logits[i].second;
        const double rounded = std::round(static_cast<double>(val) / fp.bin_width);
        if (!selected.insert(tok).second || rounded < std::numeric_limits<int32_t>::min() ||
                rounded > std::numeric_limits<int32_t>::max()) {
            fp.top_entries.clear();
            fp.top_k = 0;
            return fp;
        }
        const int32_t bin = static_cast<int32_t>(rounded);
        fp.top_entries.push_back({tok, val, bin});

        const size_t old_sz = hash_buf.size();
        hash_buf.resize(old_sz + 8);
        const uint32_t u_tok = static_cast<uint32_t>(tok);
        const uint32_t u_bin = static_cast<uint32_t>(bin);
        for (size_t b = 0; b < 4; ++b) {
            hash_buf[old_sz + b]     = static_cast<uint8_t>((u_tok >> (8 * b)) & 0xFFU);
            hash_buf[old_sz + 4 + b] = static_cast<uint8_t>((u_bin >> (8 * b)) & 0xFFU);
        }
    }

    fp.sha256_hex = hash_sha256_hex(hash_buf.data(), hash_buf.size());
    return fp;
}

ParityResult LogitFingerprintVerifier::verify_parity(
        const LogitFingerprint & expected,
        const LogitFingerprint & actual,
        float max_abs_diff_tol) {
    ParityResult res;
    if (expected.probe_position != actual.probe_position) {
        res.passed = false;
        res.reason = "probe_position_mismatch";
        return res;
    }
    if (expected.top_entries.size() != actual.top_entries.size()) {
        res.passed = false;
        res.reason = "top_k_size_mismatch";
        return res;
    }
    if (expected.sha256_hex.empty() || actual.sha256_hex.empty() || expected.top_entries.empty() ||
            expected.top_k != expected.top_entries.size() || actual.top_k != actual.top_entries.size() ||
            !std::isfinite(max_abs_diff_tol) || max_abs_diff_tol < 0.0f) {
        res.reason = "invalid_fingerprint_or_tolerance";
        return res;
    }

    res.exact_hash_match = (expected.sha256_hex == actual.sha256_hex);

    std::unordered_map<int32_t, float> actual_map;
    actual_map.reserve(actual.top_entries.size() * 2);
    for (const auto & e : actual.top_entries) {
        if (e.token_id < 0 || !std::isfinite(e.logit) || !actual_map.emplace(e.token_id, e.logit).second) {
            res.reason = "invalid_actual_logit_entries";
            return res;
        }
    }

    float max_diff = 0.0f;
    for (const auto & exp_entry : expected.top_entries) {
        if (exp_entry.token_id < 0 || !std::isfinite(exp_entry.logit)) {
            res.reason = "invalid_expected_logit_entries";
            return res;
        }
        auto it = actual_map.find(exp_entry.token_id);
        if (it == actual_map.end()) {
            res.passed       = false;
            res.max_abs_diff = std::numeric_limits<float>::infinity();
            res.reason       = "top_k_token_set_diverged";
            return res;
        }
        max_diff = std::max(max_diff, std::fabs(exp_entry.logit - it->second));
        actual_map.erase(it);
    }

    res.max_abs_diff = max_diff;
    if (max_diff <= max_abs_diff_tol) {
        res.passed = true;
        res.reason = res.exact_hash_match ? "exact_fingerprint_parity" : "within_abs_diff_tolerance";
    } else {
        res.passed = false;
        res.reason = "max_abs_diff_exceeded_tolerance";
    }
    return res;
}

// ---------------------------------------------------------------------------
// BitRotScrubber
// ---------------------------------------------------------------------------

ScrubResult BitRotScrubber::scrub_memory_slice(
        const void * data,
        size_t len,
        const std::string & expected_sha256_hex) {
    ScrubResult res;
    if (!data && len > 0) {
        res.passed = false;
        res.reason = "null_slice_pointer";
        return res;
    }
    res.actual_sha256_hex = hash_sha256_hex(data ? data : "", len);
    res.bytes_verified    = static_cast<uint64_t>(len);
    res.passed            = (res.actual_sha256_hex == to_lower_ascii(expected_sha256_hex));
    res.reason            = res.passed ? "slice_sha256_ok" : "slice_sha256_mismatch";
    return res;
}

ScrubResult BitRotScrubber::verify_manifest_chunks(
        const std::vector<ChunkExpectation> & chunks,
        const ChunkReadFn & reader) {
    ScrubResult res;
    if (!reader) {
        res.passed = false;
        res.reason = "missing_chunk_reader";
        return res;
    }

    std::vector<uint8_t> buf;
    std::string io_err;
    for (const auto & c : chunks) {
        buf.clear();
        io_err.clear();
        if (!reader(c.offset_bytes, c.length_bytes, buf, io_err) || buf.size() != c.length_bytes) {
            res.corrupted_chunk_indices.push_back(c.chunk_index);
            continue;
        }
        const std::string actual = hash_sha256_hex(buf.data(), buf.size());
        if (actual != to_lower_ascii(c.expected_sha256_hex)) {
            res.corrupted_chunk_indices.push_back(c.chunk_index);
            continue;
        }
        res.bytes_verified += c.length_bytes;
    }

    res.passed = res.corrupted_chunk_indices.empty();
    res.reason = res.passed ? "all_manifest_chunks_verified" : "manifest_chunk_corruption_detected";
    return res;
}

// ---------------------------------------------------------------------------
// AdvisoryPlanner
// ---------------------------------------------------------------------------

nlohmann::json AdvisoryRecommendation::to_json() const {
    return nlohmann::json{
        {"hardware_fingerprint", hardware_fingerprint},
        {"recommended_preset", recommended_preset},
        {"recommended_concurrency", recommended_concurrency},
        {"recommended_draft_len", recommended_draft_len},
        {"kv_quant_hint", kv_quant_hint},
        {"ssd_offload_recommended", ssd_offload_recommended},
        {"non_mutating", non_mutating},
        {"rationale", rationale},
    };
}

AdvisoryRecommendation AdvisoryPlanner::recommend(const AdvisoryInput & input) {
    AdvisoryRecommendation rec;
    rec.hardware_fingerprint = input.hardware_fingerprint;
    rec.non_mutating         = true; // Strictly advisory; never mutates saved presets.

    const bool tight_vram = (input.vram_budget_bytes < 6ULL * 1024ULL * 1024ULL * 1024ULL) || input.game_mode_risk;
    const bool tight_ram  = input.avail_ram_bytes < 4ULL * 1024ULL * 1024ULL * 1024ULL;
    const bool fast_ssd   = input.ssd_seq_read_mbps >= 2000.0;

    if (tight_ram || (input.model_size_bytes > input.avail_ram_bytes && input.avail_ram_bytes > 0)) {
        rec.recommended_preset      = "memory_guarded_ssd_stream";
        rec.recommended_concurrency = 1;
        rec.recommended_draft_len   = fast_ssd ? 6 : 3;
        rec.kv_quant_hint           = "q4_0";
        rec.ssd_offload_recommended = true;
        rec.rationale               = "Tight RAM or model larger than available RAM; cap concurrency to 1 and stream cold KV/weights from SSD.";
    } else if (tight_vram) {
        rec.recommended_preset      = "rdna2_hybrid_game_safe";
        rec.recommended_concurrency = 1;
        rec.recommended_draft_len   = 6;
        rec.kv_quant_hint           = "q8_0";
        rec.ssd_offload_recommended = input.target_ctx_tokens >= 16384;
        rec.rationale               = "VRAM constrained or game-mode contention risk; prefer hybrid offload with q8_0 KV.";
    } else {
        rec.recommended_preset      = "rdna2_balanced_speculative";
        rec.recommended_concurrency = (input.cpu_threads >= 8 && input.avail_ram_bytes >= 8ULL * 1024ULL * 1024ULL * 1024ULL) ? 2U : 1U;
        rec.recommended_draft_len   = fast_ssd ? 10 : 8;
        rec.kv_quant_hint           = (input.target_ctx_tokens >= 32768) ? "q8_0" : "f16";
        rec.ssd_offload_recommended = (input.target_ctx_tokens >= 32768);
        rec.rationale               = "Healthy RAM/VRAM headroom; enable balanced speculative drafting and optional large-ctx SSD tiering.";
    }

    return rec;
}

// ---------------------------------------------------------------------------
// Tier 3 Decoding & Drafting Extensions
// ---------------------------------------------------------------------------

FastForwardResult GrammarFastForward::compute(
        const std::string & current_output,
        const std::string & tool_name,
        const std::string & required_prefix) {
    FastForwardResult res;
    std::string target = required_prefix;
    if (target.empty() && !tool_name.empty()) {
        target = std::string("{\"name\":\"") + tool_name + "\",\"arguments\":{";
    }
    if (target.empty()) {
        res.reason = "no deterministic prefix target";
        return res;
    }
    if (current_output.size() < target.size() && target.compare(0, current_output.size(), current_output) == 0) {
        res.can_advance = true;
        res.literal_suffix = target.substr(current_output.size());
        res.reason = "unambiguous grammar prefix advance";
        return res;
    }
    res.reason = "current output already past or diverged from fixed prefix";
    return res;
}

JacobiLookaheadBuffer::JacobiLookaheadBuffer(size_t max_ngrams, size_t ngram_len)
    : max_ngrams_(std::max<size_t>(16, max_ngrams))
    , ngram_len_(std::clamp<size_t>(ngram_len, 2, 16)) {}

void JacobiLookaheadBuffer::observe_trajectory(const std::vector<int32_t> & tokens) {
    if (tokens.size() <= ngram_len_) return;
    const size_t key_len = ngram_len_ - 1;
    for (size_t i = 0; i + ngram_len_ <= tokens.size(); ++i) {
        std::vector<int32_t> key(tokens.begin() + static_cast<ptrdiff_t>(i),
                                 tokens.begin() + static_cast<ptrdiff_t>(i + key_len));
        const size_t rest = std::min<size_t>(tokens.size() - (i + key_len), 8);
        std::vector<int32_t> val(tokens.begin() + static_cast<ptrdiff_t>(i + key_len),
                                 tokens.begin() + static_cast<ptrdiff_t>(i + key_len + rest));
        if (ngrams_.size() >= max_ngrams_ && ngrams_.find(key) == ngrams_.end()) {
            ngrams_.erase(ngrams_.begin());
        }
        ngrams_[std::move(key)] = std::move(val);
    }
}

std::vector<int32_t> JacobiLookaheadBuffer::match_draft(
        const std::vector<int32_t> & context_suffix, size_t max_draft) const {
    const size_t key_len = ngram_len_ - 1;
    if (context_suffix.size() < key_len || max_draft == 0) return {};
    std::vector<int32_t> key(context_suffix.end() - static_cast<ptrdiff_t>(key_len), context_suffix.end());
    auto it = ngrams_.find(key);
    if (it == ngrams_.end()) return {};
    std::vector<int32_t> draft = it->second;
    if (draft.size() > max_draft) draft.resize(max_draft);
    return draft;
}

void JacobiLookaheadBuffer::clear() noexcept {
    ngrams_.clear();
}

EsampTopHResult EsampTopHSelector::select(
        const std::vector<float> & logits,
        float base_temp,
        double entropy_target,
        size_t max_k) {
    EsampTopHResult res;
    if (logits.empty() || max_k == 0) return res;
    const float temp = std::max(0.05f, base_temp);
    float max_l = logits[0];
    for (float l : logits) max_l = std::max(max_l, l);
    std::vector<std::pair<double, int32_t>> probs;
    probs.reserve(logits.size());
    double sum = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {
        const double p = std::exp(double(logits[i] - max_l) / double(temp));
        sum += p;
        probs.emplace_back(p, static_cast<int32_t>(i));
    }
    if (sum <= 0.0) return res;
    double H = 0.0;
    for (auto & kv : probs) {
        kv.first /= sum;
        if (kv.first > 1e-12) H -= kv.first * std::log(kv.first);
    }
    res.entropy_nats = H;
    // Scale temperature cleanly within [0.5 * base, 1.35 * base] around entropy_target.
    const double ratio = (entropy_target > 0.05) ? std::clamp(H / entropy_target, 0.5, 1.35) : 1.0;
    res.effective_temp = static_cast<float>(double(temp) * ratio);

    std::sort(probs.begin(), probs.end(), [](const auto & a, const auto & b) {
        return a.first > b.first;
    });
    const double mass_cutoff = (H <= entropy_target) ? 0.90 : 0.98;
    double cum = 0.0;
    for (size_t i = 0; i < probs.size() && res.kept_token_ids.size() < max_k; ++i) {
        res.kept_token_ids.push_back(probs[i].second);
        res.kept_probs.push_back(probs[i].first);
        cum += probs[i].first;
        if (cum >= mass_cutoff && res.kept_token_ids.size() >= 1) break;
    }
    return res;
}

nlohmann::json ThinkingBudgetPlan::to_json() const {
    return {
        {"effort", effort},
        {"budget_tokens", budget_tokens},
        {"recommended_temp", recommended_temp},
        {"allow_thinking", allow_thinking},
    };
}

ThinkingBudgetPlan ThinkingBudgetDial::resolve(
        const std::string & effort,
        int32_t explicit_budget_tokens,
        int32_t max_predict) {
    ThinkingBudgetPlan p;
    std::string e = effort;
    std::transform(e.begin(), e.end(), e.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (e.empty()) e = "medium";
    p.effort = e;
    const int32_t cap = std::max<int32_t>(0, max_predict);
    if (explicit_budget_tokens >= 0) {
        p.budget_tokens = cap > 0 ? std::min(explicit_budget_tokens, cap) : explicit_budget_tokens;
        p.allow_thinking = p.budget_tokens > 0;
        p.recommended_temp = (e == "low" || p.budget_tokens == 0) ? 0.3f : 0.6f;
        return p;
    }
    if (e == "none" || e == "off") {
        p.budget_tokens = 0;
        p.allow_thinking = false;
        p.recommended_temp = 0.25f;
    } else if (e == "low") {
        p.budget_tokens = std::min<int32_t>(512, cap);
        p.recommended_temp = 0.4f;
    } else if (e == "high") {
        p.budget_tokens = std::min<int32_t>(8192, cap);
        p.recommended_temp = 0.65f;
    } else if (e == "max") {
        p.budget_tokens = std::min<int32_t>(16384, cap);
        p.recommended_temp = 0.7f;
    } else {
        p.effort = "medium";
        p.budget_tokens = std::min<int32_t>(2048, cap);
        p.recommended_temp = 0.6f;
    }
    return p;
}

DecisionMemoCache::DecisionMemoCache(size_t max_entries)
    : max_entries_(std::max<size_t>(16, max_entries)) {}

void DecisionMemoCache::store(DecisionMemoEntry entry) {
    if (entry.state_sha256.empty()) return;
    if (entries_.find(entry.state_sha256) == entries_.end()) {
        if (entries_.size() >= max_entries_ && !order_.empty()) {
            entries_.erase(order_.front());
            order_.erase(order_.begin());
        }
        order_.push_back(entry.state_sha256);
    }
    entries_[entry.state_sha256] = std::move(entry);
}

bool DecisionMemoCache::lookup(const std::string & state_sha256, DecisionMemoEntry & out) const {
    auto it = entries_.find(state_sha256);
    if (it == entries_.end()) return false;
    out = it->second;
    return true;
}

nlohmann::json BestOfNOutcome::to_json() const {
    return {
        {"selected_slot", selected_slot},
        {"selected_score", selected_score},
        {"reason", reason},
    };
}

BestOfNOutcome BestOfNSelector::select(const std::vector<SubAgentCandidate> & candidates) {
    BestOfNOutcome best;
    if (candidates.empty()) {
        best.reason = "no candidates provided";
        return best;
    }
    size_t best_idx = 0;
    double best_score = -1e18;
    for (size_t i = 0; i < candidates.size(); ++i) {
        const auto & c = candidates[i];
        const double score = c.mean_logprob + (c.verifier_passed ? 10.0 : -10.0) - double(c.formal_violations) * 25.0;
        if (score > best_score) {
            best_score = score;
            best_idx = i;
        }
    }
    best.selected_slot = candidates[best_idx].slot_index;
    best.selected_score = best_score;
    best.reason = candidates[best_idx].verifier_passed
            ? "selected highest verifier-passing candidate"
            : "selected best-effort fallback candidate";
    return best;
}

} // namespace server_speculative_ext
