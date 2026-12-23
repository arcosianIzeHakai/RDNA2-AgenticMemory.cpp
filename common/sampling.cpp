#include "sampling.h"
#include "fly-accept.h"

#include "common.h"
#include "fit.h"
#include "log.h"
#include "reasoning-budget.h"

#include "ggml.h"
#include "../src/llama-ext.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <new>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <vector>

// the ring buffer works similarly to std::deque, but with a fixed capacity
// TODO: deduplicate with llama-impl.h
template<typename T>
struct ring_buffer {
    ring_buffer(size_t cap) : capacity(cap), data(cap) {}

    T & front() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[first];
    }

    const T & front() const {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[first];
    }

    T & back() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[pos];
    }

    const T & back() const {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[pos];
    }

    void push_back(const T & value) {
        if (sz == capacity) {
            // advance the start when buffer is full
            first = (first + 1) % capacity;
        } else {
            sz++;
        }
        data[pos] = value;
        pos = (pos + 1) % capacity;
    }

    T pop_front() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        T value = data[first];
        first = (first + 1) % capacity;
        sz--;
        return value;
    }

    const T & rat(size_t i) const {
        if (i >= sz) {
            throw std::runtime_error("ring buffer: index out of bounds");
        }
        return data[(first + sz - i - 1) % capacity];
    }

    std::vector<T> to_vector() const {
        std::vector<T> result;
        result.reserve(sz);
        for (size_t i = 0; i < sz; i++) {
            result.push_back(data[(first + i) % capacity]);
        }
        return result;
    }

    void clear() {
        // here only reset the status of the buffer
        sz = 0;
        first = 0;
        pos = 0;
    }

    bool empty() const {
        return sz == 0;
    }

    size_t size() const {
        return sz;
    }

    size_t capacity = 0;
    size_t sz = 0;
    size_t first = 0;
    size_t pos = 0;
    std::vector<T> data;
};

// ---------------------------------------------------------------------------
// Verify-batch trace (LLAMA_SPEC_TRACE): dumps the raw target distribution at
// every sampled row plus the draft token and the accept/reject decision. This
// is diagnostic instrumentation only; it does nothing unless the environment
// variable is set to a non-empty value other than "0".
// ---------------------------------------------------------------------------
namespace {

struct spec_trace_row {
    bool        verify = false;
    int         vpos   = -1;
    llama_token draft  = LLAMA_TOKEN_NULL;
};

thread_local spec_trace_row g_spec_trace_row;

bool spec_trace_enabled() {
    static const bool enabled = []() {
        const char * value = std::getenv("LLAMA_SPEC_TRACE");
        return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

void spec_trace_distribution(const char * where, struct llama_context * ctx, int idx,
                             const llama_token_data_array & cur_p, llama_token selected) {
    if (!spec_trace_enabled() || cur_p.size == 0) {
        return;
    }
    // Optional full-vocabulary logit dump for offline KLD: one dense f32 file
    // per sampled row, indexed by token id.
    if (const char * trace_dir = std::getenv("LLAMA_SPEC_TRACE_DIR")) {
        if (trace_dir[0] != '\0') {
            static int dump_index = 0;
            const int n_vocab = (int) cur_p.size;
            std::vector<float> dense((size_t) n_vocab, -INFINITY);
            for (size_t i = 0; i < cur_p.size; ++i) {
                const llama_token id = cur_p.data[i].id;
                if (id >= 0 && id < n_vocab) {
                    dense[(size_t) id] = cur_p.data[i].logit;
                }
            }
            char path[1024];
            std::snprintf(path, sizeof(path), "%s/%06d.f32", trace_dir, dump_index++);
            if (FILE * f = std::fopen(path, "wb")) {
                std::fwrite(dense.data(), sizeof(float), dense.size(), f);
                std::fclose(f);
            }
        }
    }
    constexpr int top_k = 8;
    std::vector<llama_token_data> top(cur_p.data, cur_p.data + cur_p.size);
    const int k = std::min<int>(top_k, (int) top.size());
    std::partial_sort(top.begin(), top.begin() + k, top.end(),
            [](const llama_token_data & a, const llama_token_data & b) { return a.logit > b.logit; });
    double max_logit = -INFINITY;
    for (const auto & c : top) {
        max_logit = std::max(max_logit, (double) c.logit);
    }
    double sum = 0.0;
    for (size_t i = 0; i < cur_p.size; ++i) {
        sum += std::exp((double) cur_p.data[i].logit - max_logit);
    }
    int pos_max = -1;
    if (auto * mem = llama_get_memory(ctx)) {
        pos_max = llama_memory_seq_pos_max(mem, 0);
    }
    std::fprintf(stderr, "SPECTRACE %s idx=%d verify=%d vpos=%d draft=%d selected=%d pos_max=%d top:",
            where, idx, (int) g_spec_trace_row.verify, g_spec_trace_row.vpos,
            g_spec_trace_row.draft, selected, pos_max);
    for (int i = 0; i < k; ++i) {
        const double p = sum > 0.0 ? std::exp((double) top[i].logit - max_logit) / sum : 0.0;
        std::fprintf(stderr, " %d:%.6f:%.9g", top[i].id, top[i].logit, p);
    }
    std::fprintf(stderr, "\n");
    std::fflush(stderr);
}

} // namespace

struct common_sampler {
    common_params_sampling params;

    const llama_vocab * vocab;
    struct llama_sampler * grmr;
    struct llama_sampler * rbudget;
    struct llama_sampler * chain;

    ring_buffer<llama_token> prev;

    std::vector<llama_token_data> cur;

    llama_token_data_array cur_p;

    // for rejection sampling; independent of the draft, or the target distribution is not preserved
    std::mt19937 rng;

    // Optional FLy loose-acceptance gate. Null (the default) keeps the ordinary
    // exact verification path unchanged.
    fly_accept::gate * fly_gate = nullptr;

    std::vector<std::string> tool_bias_rule_names;
    common_sampler_tool_name_bias_stats tool_bias_stats;

    // Context of the last sample call: the grammar allowed set is published to
    // it when a generated token is accepted (118).
    llama_context * last_ctx = nullptr;

    // Bounded top-logit snapshot taken before the chain truncates the array.
    std::array<llama_token_data, 64> raw_top{};
    llama_token_data_array raw_top_p{raw_top.data(), 0, -1, false};

    void capture_raw_top() {
        static const auto min_heap = [](const llama_token_data & a, const llama_token_data & b) {
            return a.logit > b.logit;
        };
        size_t n = 0;
        for (size_t i = 0; i < cur_p.size; ++i) {
            const llama_token_data & value = cur_p.data[i];
            if (n < raw_top.size()) {
                raw_top[n++] = value;
                std::push_heap(raw_top.begin(), raw_top.begin() + n, min_heap);
            } else if (value.logit > raw_top.front().logit) {
                std::pop_heap(raw_top.begin(), raw_top.begin() + n, min_heap);
                raw_top[n - 1] = value;
                std::push_heap(raw_top.begin(), raw_top.begin() + n, min_heap);
            }
        }
        raw_top_p = { raw_top.data(), n, -1, false };
    }

    void reset() {
        prev.clear();

        llama_sampler_reset(chain);
    }

    void set_logits(struct llama_context * ctx, int idx) {
        const float *       sampled_probs  = llama_get_sampled_probs_ith     (ctx, idx);
        const float *       sampled_logits = llama_get_sampled_logits_ith    (ctx, idx);
        const llama_token * sampled_ids    = llama_get_sampled_candidates_ith(ctx, idx);

        const llama_model * model = llama_get_model(ctx);
        const llama_vocab * vocab = llama_model_get_vocab(model);

        const int n_vocab = llama_vocab_n_tokens(vocab);

        if (sampled_probs) {
            const uint32_t sampled_probs_count = llama_get_sampled_probs_count_ith(ctx, idx);
            cur.resize(sampled_probs_count);
            for (uint32_t i = 0; i < sampled_probs_count; ++i) {
                cur[i] = llama_token_data{sampled_ids[i], sampled_logits[i], sampled_probs[i]};
            }
        } else if (sampled_logits) {
            const uint32_t sampled_logits_count = llama_get_sampled_logits_count_ith(ctx, idx);
            cur.resize(sampled_logits_count);
            for (uint32_t i = 0; i < sampled_logits_count; i++) {
                cur[i] = llama_token_data{sampled_ids[i], sampled_logits[i], 0.0f};
            }
        } else {
            const auto * logits = llama_get_logits_ith(ctx, idx);
            GGML_ASSERT(logits != nullptr);
            cur.resize(n_vocab);
            for (llama_token token_id = 0; token_id < n_vocab; token_id++) {
                cur[token_id] = llama_token_data{token_id, logits[token_id], 0.0f};
            }
        }

        cur_p = { cur.data(), cur.size(), -1, false };
    }

    common_time_meas tm() {
        return common_time_meas(t_total_us, params.no_perf);
    }

    mutable int64_t t_total_us = 0;
};

std::string common_params_sampling::print() const {
    char result[1024];

    snprintf(result, sizeof(result),
            "\trepeat_last_n = %d, repeat_penalty = %.3f, frequency_penalty = %.3f, presence_penalty = %.3f\n"
            "\tdry_multiplier = %.3f, dry_base = %.3f, dry_allowed_length = %d, dry_penalty_last_n = %d\n"
            "\ttop_k = %d, top_h = %.3f, top_p = %.3f, min_p = %.3f, xtc_probability = %.3f, xtc_threshold = %.3f, typical_p = %.3f, top_n_sigma = %.3f, temp = %.3f\n"
            "\tmirostat = %d, mirostat_lr = %.3f, mirostat_ent = %.3f, adaptive_target = %.3f, adaptive_decay = %.3f",
            penalty_last_n, penalty_repeat, penalty_freq, penalty_present,
            dry_multiplier, dry_base, dry_allowed_length, dry_penalty_last_n,
            top_k, top_h, top_p, min_p, xtc_probability, xtc_threshold, typ_p, top_n_sigma, temp,
            mirostat, mirostat_eta, mirostat_tau, adaptive_target, adaptive_decay);

    return std::string(result);
}

// 1142/1143 - defined below with the sampler implementations.
static llama_sampler * sampler_init_pool_dpp(int pool, float bandwidth, uint32_t seed);
static llama_sampler * sampler_init_esamp(int latent_dim, float sigma, uint32_t seed);

// 1131 - builds one distribution sampler chain from a set of sampling params.
// Used both for the request's own chain and for each phase chain of a sampler
// program, so every phase has exactly the same sampler vocabulary.
static llama_sampler * build_chain_from_params(const llama_vocab * vocab, const common_params_sampling & params) {
    llama_sampler_chain_params lparams = llama_sampler_chain_default_params();
    lparams.no_perf = params.no_perf;
    llama_sampler * chain = llama_sampler_chain_init(lparams);
    std::vector<llama_sampler *> samplers;

    // logit bias: user biases + model suppress tokens (-INFINITY)
    {
        std::vector<llama_logit_bias> merged = params.logit_bias;

        int32_t n_suppress = 0;
        const llama_token * suppress = llama_vocab_get_suppress_tokens(vocab, &n_suppress);
        for (int32_t i = 0; i < n_suppress; ++i) {
            merged.push_back({ suppress[i], -INFINITY });
        }

        if (!merged.empty()) {
            samplers.push_back(llama_sampler_init_logit_bias(llama_vocab_n_tokens(vocab), merged.size(), merged.data()));
        }
    }

    if (params.mirostat == 0) {

        bool use_adaptive_p = false; // see below
        bool use_pool_dpp = false;
        bool use_esamp = false;

        for (const auto & cnstr : params.samplers) {
            switch (cnstr) {
                case COMMON_SAMPLER_TYPE_DRY:
                    {
                        std::vector<const char *> c_breakers;
                        c_breakers.reserve(params.dry_sequence_breakers.size());
                        for (const auto & str : params.dry_sequence_breakers) {
                            c_breakers.push_back(str.c_str());
                        }
                        samplers.push_back(llama_sampler_init_dry(vocab, params.dry_multiplier, params.dry_base, params.dry_allowed_length, params.dry_penalty_last_n, c_breakers.data(), c_breakers.size()));
                    }
                    break;
                case COMMON_SAMPLER_TYPE_TOP_K:
                    samplers.push_back(llama_sampler_init_top_k(params.top_k));
                    break;
                case COMMON_SAMPLER_TYPE_TOP_H:
                    samplers.push_back(llama_sampler_init_top_h(params.top_h, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_TOP_P:
                    samplers.push_back(llama_sampler_init_top_p(params.top_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_TOP_N_SIGMA:
                    samplers.push_back(llama_sampler_init_top_n_sigma(params.top_n_sigma));
                    break;
                case COMMON_SAMPLER_TYPE_MIN_P:
                    samplers.push_back(llama_sampler_init_min_p(params.min_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_XTC:
                    samplers.push_back(llama_sampler_init_xtc(params.xtc_probability, params.xtc_threshold, params.min_keep, params.seed));
                    break;
                case COMMON_SAMPLER_TYPE_TYPICAL_P:
                    samplers.push_back(llama_sampler_init_typical(params.typ_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_TEMPERATURE:
                    samplers.push_back(llama_sampler_init_temp_ext(params.temp, params.dynatemp_range, params.dynatemp_exponent));
                    break;
                case COMMON_SAMPLER_TYPE_INFILL:
                    samplers.push_back(llama_sampler_init_infill(vocab));
                    break;
                case COMMON_SAMPLER_TYPE_PENALTIES:
                    samplers.push_back(llama_sampler_init_penalties(llama_vocab_n_tokens(vocab), params.penalty_last_n, params.penalty_repeat, params.penalty_freq, params.penalty_present));
                    break;
                case COMMON_SAMPLER_TYPE_ADAPTIVE_P:
                    // the `adaptive-p` sampler is like `dist` and `mirostat` in that it selects
                    // a single token, so we will add `dist` at the end of the chain by default,
                    // unless the user specifically included `adaptive-p`. we set this flag here
                    // so we know to add the sampler at the very end.
                    use_adaptive_p = true;
                    break;
                case COMMON_SAMPLER_TYPE_POOL_DPP:
                    // 1142 - selects the token itself; no trailing dist.
                    use_pool_dpp = true;
                    samplers.push_back(sampler_init_pool_dpp(params.pool_dpp_pool,
                            params.pool_dpp_bandwidth, params.seed));
                    break;
                case COMMON_SAMPLER_TYPE_ESAMP:
                    // 1143 - latent-space stochastic selection; no trailing dist.
                    use_esamp = true;
                    samplers.push_back(sampler_init_esamp(params.esamp_latent_dim,
                            params.esamp_sigma, params.seed));
                    break;
                default:
                    GGML_ASSERT(false && "unknown sampler type");
            }
        }
        if (use_adaptive_p) {
            // only if user explicitly included adaptive-p sampler
            samplers.push_back(llama_sampler_init_adaptive_p(params.adaptive_target, params.adaptive_decay, params.seed));
        } else if (use_pool_dpp || use_esamp) {
            // 1142/1143 - these samplers select the token themselves.
        } else {
            // Keep distribution sampling when callers request probabilities.
            const bool greedy = params.n_probs == 0 && !params.samplers.empty() &&
                ((params.samplers.back() == COMMON_SAMPLER_TYPE_TEMPERATURE && params.temp == 0.0f && params.dynatemp_range == 0.0f) ||
                 (params.samplers.back() == COMMON_SAMPLER_TYPE_TOP_K && params.top_k == 1));
            samplers.push_back(greedy ? llama_sampler_init_greedy() : llama_sampler_init_dist(params.seed));
        }
    } else if (params.mirostat == 1) {
        samplers.push_back(llama_sampler_init_temp(params.temp));
        samplers.push_back(llama_sampler_init_mirostat(llama_vocab_n_tokens(vocab), params.seed, params.mirostat_tau, params.mirostat_eta, 100));
    } else if (params.mirostat == 2) {
        samplers.push_back(llama_sampler_init_temp(params.temp));
        samplers.push_back(llama_sampler_init_mirostat_v2(params.seed, params.mirostat_tau, params.mirostat_eta));
    } else {
        GGML_ASSERT(false && "unknown mirostat version");
    }

    for (auto * smpl : samplers) {
        llama_sampler_chain_add(chain, smpl);
    }
    return chain;
}

// 1131 - sampler program: routes apply/accept between per-phase chains.
// The DEFAULT phase owns the request's original chain; other phases are
// built lazily from the same params with their overrides applied and are
// replayed the whole accepted-token history, so a late switch still sees the
// repetition history.
struct common_phase_program {
    llama_sampler base;

    const llama_vocab * vocab = nullptr;
    common_params_sampling params;
    std::map<common_sampler_phase, common_sampler_phase_overrides> program;
    std::map<common_sampler_phase, llama_sampler *> chains; // owned
    common_sampler_phase active = COMMON_SAMPLER_PHASE_DEFAULT;
    std::vector<llama_token> history;
    size_t history_cap = 8192;
    bool auto_repetition = true;
    bool follow_tool_grammar = false;
    bool accepting_generated = true;
    std::vector<llama_token> generated_suffix;
    size_t repeat_window = 48;
    uint64_t phase_switches = 0;
};

static llama_sampler * phase_program_get_chain(common_phase_program * self, common_sampler_phase phase) {
    auto it = self->chains.find(phase);
    if (it != self->chains.end()) return it->second;
    common_params_sampling adjusted = self->params;
    const auto overrides = self->program.find(phase);
    if (overrides != self->program.end()) {
        const auto & o = overrides->second;
        if (o.temperature >= 0.0f) adjusted.temp = o.temperature;
        if (o.dry_multiplier >= 0.0f) adjusted.dry_multiplier = o.dry_multiplier;
        if (o.dry_allowed_length >= 0) adjusted.dry_allowed_length = o.dry_allowed_length;
        if (o.top_k > 0) adjusted.top_k = o.top_k;
    }
    llama_sampler * chain = build_chain_from_params(self->vocab, adjusted);
    if (!chain) return nullptr;
    // Replay history so DRY/penalties see the tokens accepted before the phase
    // chain existed.
    for (const llama_token token : self->history) {
        llama_sampler_accept(chain, token);
    }
    self->chains[phase] = chain;
    return chain;
}

static void phase_program_set_phase(common_phase_program * self, common_sampler_phase phase) {
    if (self->active == phase) return;
    self->active = phase;
    ++self->phase_switches;
}

// A suffix repeated at least three times over at least four tokens is a loop.
static bool phase_program_repetition(const std::vector<llama_token> & history,
        size_t window, size_t min_period = 4, size_t min_repeats = 3) {
    const size_t n = std::min(history.size(), window);
    if (n < min_period * min_repeats) return false;
    const size_t tail = history.size();
    for (size_t period = min_period; period <= n / min_repeats; ++period) {
        size_t repeats = 1;
        while ((repeats + 1) * period <= n &&
                std::equal(history.begin() + tail - period, history.begin() + tail,
                        history.begin() + tail - (repeats + 1) * period)) {
            ++repeats;
        }
        if (repeats >= min_repeats) return true;
    }
    return false;
}

static const char * phase_program_name(const struct llama_sampler * /*smpl*/) {
    return "phase-program";
}

static void phase_program_accept(struct llama_sampler * smpl, llama_token token) {
    auto * self = (common_phase_program *) smpl->ctx;
    self->history.push_back(token);
    if (self->history.size() > self->history_cap) {
        self->history.erase(self->history.begin(),
                self->history.begin() + (self->history.size() - self->history_cap));
    }
    for (auto & entry : self->chains) {
        llama_sampler_accept(entry.second, token);
    }
    if (self->follow_tool_grammar) {
        if (!self->accepting_generated) {
            self->generated_suffix.clear();
            return;
        }
        self->generated_suffix.push_back(token);
        if (self->generated_suffix.size() > self->repeat_window) self->generated_suffix.erase(self->generated_suffix.begin());
    }
    if (self->auto_repetition && self->active != COMMON_SAMPLER_PHASE_REPETITION &&
            self->program.count(COMMON_SAMPLER_PHASE_REPETITION) != 0 &&
            phase_program_repetition(self->follow_tool_grammar ? self->generated_suffix : self->history, self->repeat_window)) {
        phase_program_set_phase(self, COMMON_SAMPLER_PHASE_REPETITION);
    }
}

static void phase_program_apply(struct llama_sampler * smpl, llama_token_data_array * cur_p) {
    auto * self = (common_phase_program *) smpl->ctx;
    llama_sampler * chain = phase_program_get_chain(self, self->active);
    if (chain) {
        llama_sampler_apply(chain, cur_p);
    } else {
        // A phase chain that cannot be built is inert: keep the candidates.
        cur_p->selected = 0;
    }
}

static void phase_program_reset(struct llama_sampler * smpl) {
    auto * self = (common_phase_program *) smpl->ctx;
    self->history.clear();
    self->generated_suffix.clear();
    if (self->follow_tool_grammar) phase_program_set_phase(self, COMMON_SAMPLER_PHASE_DEFAULT);
    for (auto & entry : self->chains) {
        llama_sampler_reset(entry.second);
    }
}

static struct llama_sampler * phase_program_clone(const struct llama_sampler * smpl);

static llama_sampler_i phase_program_iface = {
    /* .name   = */ phase_program_name,
    /* .accept = */ phase_program_accept,
    /* .apply  = */ phase_program_apply,
    /* .reset  = */ phase_program_reset,
    /* .clone  = */ phase_program_clone,
    /* .free   = */ [](struct llama_sampler * s) {
        auto * self = (common_phase_program *) s->ctx;
        for (auto & entry : self->chains) llama_sampler_free(entry.second);
        delete self;
    },
};

static struct llama_sampler * phase_program_clone(const struct llama_sampler * smpl) {
    const auto * src = (const common_phase_program *) smpl->ctx;
    auto * dst = new common_phase_program{};
    dst->vocab = src->vocab;
    dst->params = src->params;
    dst->program = src->program;
    dst->active = src->active;
    dst->history = src->history;
    dst->history_cap = src->history_cap;
    dst->auto_repetition = src->auto_repetition;
    dst->follow_tool_grammar = src->follow_tool_grammar;
    dst->accepting_generated = src->accepting_generated;
    dst->generated_suffix = src->generated_suffix;
    dst->repeat_window = src->repeat_window;
    dst->phase_switches = src->phase_switches;
    for (const auto & entry : src->chains) {
        dst->chains[entry.first] = llama_sampler_clone(entry.second);
    }
    return llama_sampler_init(&phase_program_iface, dst);
}

// 1142 - PoolDPP: determinantal sampling over a candidate pool.
//
// The pool is the m highest-probability tokens. With quality q_i = p_i and a
// logit-distance similarity S_ij = exp(-(l_i - l_j)^2 / (2 h^2)), the
// L-ensemble kernel L = diag(q) S diag(q) defines a distribution over subsets
// proportional to det(L_A): similar tokens repel each other. One subset is
// drawn exactly (full enumeration, m <= 10) and its highest-quality member is
// the sampled token. Unlike plain categorical sampling the same token is
// unlikely twice in a row without collapsing onto low-probability text.
struct common_pool_dpp {
    llama_sampler base;
    std::mt19937 rng;
    int pool = 8;
    float bandwidth = 0.0f;
};

static double determinant(std::vector<double> matrix, int n) {
    double det = 1.0;
    for (int col = 0; col < n; ++col) {
        int pivot = col;
        for (int row = col + 1; row < n; ++row) {
            if (std::fabs(matrix[(size_t) row * n + col]) > std::fabs(matrix[(size_t) pivot * n + col])) pivot = row;
        }
        if (std::fabs(matrix[(size_t) pivot * n + col]) < 1e-12) return 0.0;
        if (pivot != col) {
            for (int k = 0; k < n; ++k) std::swap(matrix[(size_t) pivot * n + k], matrix[(size_t) col * n + k]);
            det = -det;
        }
        det *= matrix[(size_t) col * n + col];
        for (int row = col + 1; row < n; ++row) {
            const double factor = matrix[(size_t) row * n + col] / matrix[(size_t) col * n + col];
            for (int k = col; k < n; ++k) matrix[(size_t) row * n + k] -= factor * matrix[(size_t) col * n + k];
        }
    }
    return det;
}

static void softmax_into(llama_token_data_array * cur_p, float temperature) {
    float best = -INFINITY;
    for (size_t i = 0; i < cur_p->size; ++i) best = std::max(best, cur_p->data[i].logit);
    double sum = 0.0;
    for (size_t i = 0; i < cur_p->size; ++i) {
        const double p = std::exp(((double) cur_p->data[i].logit - best) / temperature);
        cur_p->data[i].p = (float) p;
        sum += p;
    }
    if (sum <= 0.0) sum = 1.0;
    for (size_t i = 0; i < cur_p->size; ++i) cur_p->data[i].p = (float) (cur_p->data[i].p / sum);
}

static const char * pool_dpp_name(const struct llama_sampler * /*smpl*/) { return "pool-dpp"; }
static void pool_dpp_accept(struct llama_sampler * /*smpl*/, llama_token /*token*/) {}
static void pool_dpp_reset(struct llama_sampler * /*smpl*/) {}
static struct llama_sampler * pool_dpp_clone(const struct llama_sampler * smpl);

static void pool_dpp_apply(struct llama_sampler * smpl, llama_token_data_array * cur_p) {
    auto * self = (common_pool_dpp *) smpl->ctx;
    const size_t n = cur_p->size;
    if (n == 0) return;
    softmax_into(cur_p, 1.0f);
    const int m = (int) std::min<size_t>(std::max(2, std::min(self->pool, 10)), n);
    std::vector<size_t> index(n);
    for (size_t i = 0; i < n; ++i) index[i] = i;
    std::partial_sort(index.begin(), index.begin() + m, index.end(),
            [&](size_t a, size_t b) { return cur_p->data[a].p > cur_p->data[b].p; });

    double mean = 0.0;
    for (int i = 0; i < m; ++i) mean += cur_p->data[index[i]].logit;
    mean /= m;
    double variance = 0.0;
    for (int i = 0; i < m; ++i) {
        const double d = cur_p->data[index[i]].logit - mean;
        variance += d * d;
    }
    const double bandwidth = self->bandwidth > 0.0f ? self->bandwidth : std::sqrt(variance / m) + 1e-3;

    std::vector<double> kernel((size_t) m * m);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < m; ++j) {
            const double qi = std::sqrt((double) cur_p->data[index[i]].p);
            const double qj = std::sqrt((double) cur_p->data[index[j]].p);
            const double dl = cur_p->data[index[i]].logit - cur_p->data[index[j]].logit;
            kernel[(size_t) i * m + j] = qi * qj * std::exp(-(dl * dl) / (2.0 * bandwidth * bandwidth));
        }
    }
    const size_t masks = (size_t) 1 << m;
    std::vector<double> weights(masks, 0.0);
    double total = 0.0;
    std::vector<double> submatrix;
    for (size_t mask = 1; mask < masks; ++mask) {
        int members[10];
        int count = 0;
        for (int bit = 0; bit < m; ++bit) if (mask & ((size_t) 1 << bit)) members[count++] = bit;
        submatrix.resize((size_t) count * count);
        for (int a = 0; a < count; ++a) {
            for (int b = 0; b < count; ++b) {
                submatrix[(size_t) a * count + b] = kernel[(size_t) members[a] * m + members[b]];
            }
        }
        const double weight = std::max(0.0, determinant(submatrix, count));
        weights[mask] = weight;
        total += weight;
    }
    size_t chosen = 1;
    if (total > 0.0) {
        std::uniform_real_distribution<double> uniform(0.0, total);
        double u = uniform(self->rng);
        for (size_t mask = 1; mask < masks; ++mask) {
            if (weights[mask] <= 0.0) continue;
            chosen = mask;
            if ((u -= weights[mask]) <= 0.0) break;
        }
    } else {
        chosen = (size_t) 1 << 0; // degenerate kernel: the best token alone
    }
    // The subset fixes which tokens may appear; the token itself is drawn by
    // quality within it, so a diverse subset is not collapsed to its leader.
    double quality = 0.0;
    for (int bit = 0; bit < m; ++bit) if (chosen & ((size_t) 1 << bit)) quality += cur_p->data[index[bit]].p;
    size_t best = index[0];
    if (quality > 0.0) {
        std::uniform_real_distribution<double> uniform(0.0, quality);
        double u = uniform(self->rng);
        for (int bit = 0; bit < m; ++bit) {
            if (!(chosen & ((size_t) 1 << bit))) continue;
            best = index[bit];
            if ((u -= cur_p->data[index[bit]].p) <= 0.0) break;
        }
    }
    cur_p->selected = (int64_t) best;
}

static llama_sampler_i pool_dpp_iface = {
    /* .name   = */ pool_dpp_name,
    /* .accept = */ pool_dpp_accept,
    /* .apply  = */ pool_dpp_apply,
    /* .reset  = */ pool_dpp_reset,
    /* .clone  = */ pool_dpp_clone,
    /* .free   = */ [](struct llama_sampler * s) { delete (common_pool_dpp *) s->ctx; },
};

static struct llama_sampler * pool_dpp_clone(const struct llama_sampler * smpl) {
    const auto * src = (const common_pool_dpp *) smpl->ctx;
    auto * dst = new common_pool_dpp(*src);
    return llama_sampler_init(&pool_dpp_iface, dst);
}

static llama_sampler * sampler_init_pool_dpp(int pool, float bandwidth, uint32_t seed) {
    auto * ctx = new common_pool_dpp{};
    ctx->rng.seed(seed);
    ctx->pool = pool;
    ctx->bandwidth = bandwidth;
    return llama_sampler_init(&pool_dpp_iface, ctx);
}

// 1143 - ESamp: stochastic sampling in a distilled latent space.
//
// The logit vector is compressed into a d-dimensional orthonormal basis
// (a fixed Gaussian basis, Gram-Schmidt normalized once per vocabulary). A
// Gaussian perturbation is drawn in those latent coordinates only and decoded
// back into logit space, so the noise moves along d coherent directions
// instead of independently per token. The perturbed logits are then sampled
// categorically. This keeps every sample inside the coherent region the model
// actually represents while varying which mode is chosen.
struct common_esamp {
    llama_sampler base;
    std::mt19937 rng;
    int latent_dim = 16;
    float sigma = 0.35f;
    std::vector<float> basis; // latent_dim rows of vocab entries, orthonormal
    size_t basis_vocab = 0;
};

static void esamp_ensure_basis(common_esamp * self, size_t n) {
    if (self->basis_vocab == n && !self->basis.empty()) return;
    const int d = std::max(1, std::min(self->latent_dim, (int) n));
    self->basis.assign((size_t) d * n, 0.0f);
    std::mt19937 gen(0x4553414du); // fixed basis: the latent space is stable across calls
    std::normal_distribution<float> normal;
    for (auto & value : self->basis) value = normal(gen);
    for (int row = 0; row < d; ++row) {
        float * r = self->basis.data() + (size_t) row * n;
        for (int prev = 0; prev < row; ++prev) {
            const float * q = self->basis.data() + (size_t) prev * n;
            double dot = 0.0;
            for (size_t i = 0; i < n; ++i) dot += (double) r[i] * q[i];
            for (size_t i = 0; i < n; ++i) r[i] -= (float) dot * q[i];
        }
        double norm = 0.0;
        for (size_t i = 0; i < n; ++i) norm += (double) r[i] * r[i];
        norm = std::sqrt(norm) + 1e-9;
        for (size_t i = 0; i < n; ++i) r[i] = (float) (r[i] / norm);
    }
    self->basis_vocab = n;
}

static const char * esamp_name(const struct llama_sampler * /*smpl*/) { return "esamp"; }
static void esamp_accept(struct llama_sampler * /*smpl*/, llama_token /*token*/) {}
static void esamp_reset(struct llama_sampler * /*smpl*/) {}
static struct llama_sampler * esamp_clone(const struct llama_sampler * smpl);

static void esamp_apply(struct llama_sampler * smpl, llama_token_data_array * cur_p) {
    auto * self = (common_esamp *) smpl->ctx;
    const size_t n = cur_p->size;
    if (n == 0) return;
    esamp_ensure_basis(self, n);
    const int d = std::max(1, std::min(self->latent_dim, (int) n));

    // Only the perturbation is decoded back: at sigma 0 the logits are
    // unchanged and ESamp is exactly categorical sampling.
    std::vector<float> perturbation(d, 0.0f);
    std::normal_distribution<float> normal;
    for (int row = 0; row < d; ++row) perturbation[row] = self->sigma * normal(self->rng);

    for (size_t i = 0; i < n; ++i) {
        double delta = 0.0;
        for (int row = 0; row < d; ++row) delta += (double) self->basis[(size_t) row * n + i] * perturbation[row];
        cur_p->data[i].logit += (float) delta;
    }
    softmax_into(cur_p, 1.0f);
    // Draw by cumulative mass over the computed probabilities.
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    const double u = uniform(self->rng);
    double mass = 0.0;
    size_t chosen = n - 1;
    for (size_t i = 0; i < n; ++i) {
        mass += cur_p->data[i].p;
        if (u <= mass) { chosen = i; break; }
    }
    cur_p->selected = (int64_t) chosen;
}

static llama_sampler_i esamp_iface = {
    /* .name   = */ esamp_name,
    /* .accept = */ esamp_accept,
    /* .apply  = */ esamp_apply,
    /* .reset  = */ esamp_reset,
    /* .clone  = */ esamp_clone,
    /* .free   = */ [](struct llama_sampler * s) { delete (common_esamp *) s->ctx; },
};

static struct llama_sampler * esamp_clone(const struct llama_sampler * smpl) {
    const auto * src = (const common_esamp *) smpl->ctx;
    auto * dst = new common_esamp(*src);
    return llama_sampler_init(&esamp_iface, dst);
}

static llama_sampler * sampler_init_esamp(int latent_dim, float sigma, uint32_t seed) {
    auto * ctx = new common_esamp{};
    ctx->rng.seed(seed);
    ctx->latent_dim = latent_dim;
    ctx->sigma = sigma;
    return llama_sampler_init(&esamp_iface, ctx);
}

struct common_sampler * common_sampler_init(
        const struct llama_model * model,
        struct common_params_sampling & params) {
    if (!std::isfinite(params.penalty_repeat) ||
        params.penalty_repeat <= 0.0f ||
        !std::isfinite(1.0f/params.penalty_repeat)) {
        throw std::invalid_argument("penalty_repeat must be finite and greater than 0");
    }
    if (!std::isfinite(params.penalty_freq)) {
        throw std::invalid_argument("penalty_freq must be finite");
    }
    if (!std::isfinite(params.penalty_present)) {
        throw std::invalid_argument("penalty_present must be finite");
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    if (!common_grammar_value(params.grammar).empty()) {
        for (const auto & b : params.logit_bias) {
            if (b.bias == -INFINITY && llama_vocab_is_eog(vocab, b.token)) {
                throw std::invalid_argument("EOG tokens cannot be banned when a grammar is set");
            }
        }
    }
    llama_sampler * grmr = nullptr;
    llama_sampler * rbudget = nullptr;
    llama_sampler * chain = nullptr;

    const std::string & grammar_str = common_grammar_value(params.grammar);
    if (grammar_str.compare(0, 11, "%llguidance") == 0) {
#ifdef LLAMA_USE_LLGUIDANCE
        grmr = llama_sampler_init_llg(vocab, "lark", grammar_str.c_str());
#else
        throw std::runtime_error("failed to parse grammar: llguidance is not enabled");
#endif // LLAMA_USE_LLGUIDANCE
    } else {
        std::vector<std::string> trigger_patterns;
        std::vector<llama_token> trigger_tokens;
        for (const auto & trigger : params.grammar_triggers) {
            switch (trigger.type) {
                case COMMON_GRAMMAR_TRIGGER_TYPE_WORD:
                {
                    const auto & word = trigger.value;
                    trigger_patterns.push_back(regex_escape(word));
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN:
                {
                    trigger_patterns.push_back(trigger.value);
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL:
                {
                    const auto & pattern = trigger.value;
                    std::string anchored = "^$";
                    if (!pattern.empty()) {
                        anchored = (pattern.front() != '^' ? "^" : "")
                            + pattern
                            + (pattern.back() != '$' ? "$" : "");
                    }
                    trigger_patterns.push_back(anchored);
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN:
                {
                    const auto token = trigger.token;
                    trigger_tokens.push_back(token);
                    break;
                }
                default:
                    throw std::runtime_error(
                        "unknown grammar trigger type: " + std::to_string(trigger.type));
            }
        }

        std::vector<const char *> trigger_patterns_c;
        trigger_patterns_c.reserve(trigger_patterns.size());
        for (const auto & regex : trigger_patterns) {
            trigger_patterns_c.push_back(regex.c_str());
        }

        if (!grammar_str.empty()) {
             if (params.grammar_lazy) {
                 grmr = llama_sampler_init_grammar_lazy_patterns(vocab, grammar_str.c_str(), "root",
                         trigger_patterns_c.data(), trigger_patterns_c.size(),
                         trigger_tokens.data(), trigger_tokens.size());
             } else {
                 grmr = llama_sampler_init_grammar(vocab, grammar_str.c_str(), "root");
             }
        }
    }
    if (!grmr && !grammar_str.empty()) {
        throw std::runtime_error("failed to parse grammar");
    }

    // Compute prefill tokens from the generation prompt
    std::vector<llama_token> prefill_tokens;
    if (!params.generation_prompt.empty()) {
        GGML_ASSERT(vocab != nullptr);
        auto tokens = common_tokenize(vocab, params.generation_prompt, false, true);
        for (size_t i = 0; i < tokens.size(); i++) {
            std::string piece = common_token_to_piece(vocab, tokens[i], true);
            if (i == 0 && !piece.empty() && std::isspace((unsigned char) piece[0]) &&
                    !std::isspace((unsigned char) params.generation_prompt[0])) {
                // Some tokenizers add a leading space before the first special token.
                continue;
            }
            LOG_DBG("%s: prefill token: %d = %s\n", __func__, tokens[i], piece.c_str());
            prefill_tokens.push_back(tokens[i]);
        }
    }

    // Feed generation prompt tokens to the grammar sampler so it advances past
    // tokens the template already placed in the prompt.
    // Only applies to output-format and tool-call grammars; user-supplied grammars must not be prefilled.
    const bool has_reasoning_tags =
        !params.reasoning_budget_start.empty() &&
        !params.reasoning_budget_end.empty();
    const bool skip_grammar_prefill =
        params.grammar.type == COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT &&
        has_reasoning_tags;
    if (grmr && !params.grammar_lazy && common_grammar_needs_prefill(params.grammar) && !skip_grammar_prefill) {
        try {
            for (const auto & token : prefill_tokens) {
                llama_sampler_accept(grmr, token);
                LOG_DBG("%s: grammar accepted prefill token (%d)\n", __func__, token);
            }
        } catch (std::exception &e) {
            LOG_ERR("%s: error initializing grammar sampler for grammar:\n%s\n\nGeneration prompt:\n'%s'\n", __func__,
                common_grammar_value(params.grammar).c_str(), params.generation_prompt.c_str());
            throw e;
        }
    }

    // reasoning budget sampler. Tracking/control modes observe reasoning state even when the token budget is unlimited.
    const bool need_rbudget_for_grammar =
        params.grammar_lazy ||
        (grmr && params.grammar.type == COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT);
    if (has_reasoning_tags &&
            (need_rbudget_for_grammar || params.reasoning_budget_tokens >= 0 ||
             params.reasoning_budget_tracking || params.reasoning_control)) {
        rbudget = common_reasoning_budget_init(
            vocab,
            {params.reasoning_budget_start},
            params.reasoning_budget_end,
            params.reasoning_budget_forced,
            params.reasoning_budget_tokens < 0 ? INT_MAX : params.reasoning_budget_tokens);
        // 1132 - the ramp is consumed by the budget sampler's own apply step,
        // which generation control runs before the sampler chain.
        common_reasoning_budget_set_ramp(rbudget,
                params.reasoning_budget_ramp_strength, params.reasoning_budget_ramp_window);

        for (const auto & token : prefill_tokens) {
            llama_sampler_accept(rbudget, token);
            LOG_DBG("%s: reasoning-budget accepted prefill token (%d)\n", __func__, token);
        }
    }

    // 1131 - the distribution chain now lives in build_chain_from_params so a
    // sampler program can build one chain per phase from the same params.
    chain = build_chain_from_params(vocab, params);

    if (grmr && params.backend_sampling) {
        LOG_WRN("%s: backend sampling is not compatible with grammar, disabling\n", __func__);

        params.backend_sampling = false;
    }

    if (rbudget && params.backend_sampling) {
        LOG_WRN("%s: backend sampling is not compatible with reasoning budget, disabling\n", __func__);

        params.backend_sampling = false;
    }

    auto * result = new common_sampler {
        /* .params  = */ params,
        /* .vocab   = */ vocab,
        /* .grmr    = */ grmr,
        /* .rbudget = */ rbudget,
        /* .chain   = */ chain,
        /* .prev    = */ ring_buffer<llama_token>(std::max(32, params.n_prev)),
        /* .cur     = */ {},
        /* .cur_p   = */ {},
        // mix it, the chain and the draft are seeded from this one too
        /* .rng     = */ std::mt19937(llama_sampler_get_seed(chain) ^ 0x9e3779b9u),
        /* .tool_bias_rule_names = */ {},
        /* .tool_bias_stats = */ {},
    };

    return result;
}

void common_sampler_free(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return;
    }

    llama_sampler_free(gsmpl->grmr);
    llama_sampler_free(gsmpl->rbudget);
    llama_sampler_free(gsmpl->chain);

    delete gsmpl;
}

void common_sampler_set_tool_name_bias(
        struct common_sampler * gsmpl,
        const std::vector<common_tool_name_bias> & biases) {
    if (!gsmpl || !gsmpl->grmr) {
        return;
    }
    gsmpl->tool_bias_stats = {};
    for (const auto & rule_name : gsmpl->tool_bias_rule_names) {
        llama_sampler_set_tool_name_bias(gsmpl->grmr, rule_name.c_str(), 0.0f);
    }
    gsmpl->tool_bias_rule_names.clear();
    constexpr size_t max_tool_biases = 512;
    constexpr size_t max_tool_name_bytes = 256;
    for (size_t i = 0; i < std::min(biases.size(), max_tool_biases); ++i) {
        const auto & entry = biases[i];
        if (entry.name.size() > max_tool_name_bytes) {
            continue;
        }
        if (!std::isfinite(entry.bias) || entry.bias <= 0.0f) {
            continue;
        }
        const auto rule_name = common_tool_name_rule_name(entry.name);
        if (llama_sampler_set_tool_name_bias(gsmpl->grmr, rule_name.c_str(), std::min(entry.bias, 2.0f))) {
            gsmpl->tool_bias_rule_names.push_back(rule_name);
        }
    }
}

common_sampler_tool_name_bias_stats common_sampler_get_tool_name_bias_stats(
        const struct common_sampler * gsmpl) {
    return gsmpl ? gsmpl->tool_bias_stats : common_sampler_tool_name_bias_stats{};
}

bool common_sampler_has_tool_name_bias(const struct common_sampler * gsmpl) {
    return gsmpl && !gsmpl->tool_bias_rule_names.empty();
}

static bool grammar_should_apply(struct common_sampler * gsmpl) {
    if (!gsmpl->grmr) {
        return false;
    }
    if (!gsmpl->rbudget) {
        return true;
    }
    const auto state = common_reasoning_budget_get_state(gsmpl->rbudget);
    if (gsmpl->params.grammar_lazy) {
        // if grammar is lazy, only apply when reasoning budget is not active
        return state == REASONING_BUDGET_IDLE || state == REASONING_BUDGET_DONE;
    }
    if (gsmpl->params.grammar.type == COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT) {
        return state == REASONING_BUDGET_IDLE || state == REASONING_BUDGET_DONE;
    }
    return true;
}

static bool is_phase_program(const llama_sampler * chain);

static void update_tool_grammar_phase(common_sampler * gsmpl) {
    if (!gsmpl || !is_phase_program(gsmpl->chain)) return;
    auto * phase = static_cast<common_phase_program *>(gsmpl->chain->ctx);
    if (!phase->follow_tool_grammar || phase->active == COMMON_SAMPLER_PHASE_REPETITION) return;
    const bool tool_arguments = gsmpl->params.grammar.type == COMMON_GRAMMAR_TYPE_TOOL_CALLS &&
            gsmpl->grmr && llama_sampler_grammar_is_active(gsmpl->grmr) && grammar_should_apply(gsmpl);
    phase_program_set_phase(phase, tool_arguments ? COMMON_SAMPLER_PHASE_TOOL_ARGUMENTS : COMMON_SAMPLER_PHASE_DEFAULT);
}

static bool reasoning_budget_is_active(common_reasoning_budget_state state) {
    return state == REASONING_BUDGET_COUNTING || state == REASONING_BUDGET_WAITING_UTF8;
}

static bool common_sampler_force_reasoning_end_on_eog(struct common_sampler * gsmpl, llama_token id) {
    if (!gsmpl || !gsmpl->rbudget || !gsmpl->vocab || id == LLAMA_TOKEN_NULL) {
        return false;
    }
    if (!llama_vocab_is_eog(gsmpl->vocab, id)) {
        return false;
    }
    if (!reasoning_budget_is_active(common_reasoning_budget_get_state(gsmpl->rbudget))) {
        return false;
    }
    if (!common_reasoning_budget_force_end(gsmpl->rbudget)) {
        return false;
    }

    LOG_WRN("%s: sampled EOG while reasoning is active; forcing reasoning end sequence instead\n", __func__);
    return true;
}

// 118 - publish the grammar's allowed set for the next decode on the context
// that produced the logits. Must run after the grammar accepted the token.
static void publish_next_allowed_tokens(common_sampler * gsmpl) {
    llama_context * ctx = gsmpl->last_ctx;
    if (!ctx) {
        return;
    }

    // The context reads the same variable; skip the extra mask pass when off.
    static const bool lm_head_slice = [] {
        const char * v = std::getenv("LLAMA_LM_HEAD_SLICE");
        return v != nullptr && std::atoi(v) != 0;
    }();

    if (!lm_head_slice || !gsmpl->grmr || !grammar_should_apply(gsmpl) ||
            !llama_sampler_grammar_is_active(gsmpl->grmr)) {
        llama_clear_next_allowed_tokens(ctx);
        return;
    }

    const int32_t n_vocab = llama_vocab_n_tokens(gsmpl->vocab);
    if (n_vocab <= 0) {
        llama_clear_next_allowed_tokens(ctx);
        return;
    }

    std::vector<llama_token_data> candidates(static_cast<size_t>(n_vocab));
    for (int32_t i = 0; i < n_vocab; ++i) {
        candidates[size_t(i)] = { i, 0.0f, 0.0f };
    }
    llama_token_data_array cur_p = { candidates.data(), candidates.size(), -1, false };

    // apply() only reads the grammar state and masks logits, so this does not
    // advance the grammar.
    llama_sampler_apply(gsmpl->grmr, &cur_p);

    std::vector<llama_token> allowed;
    allowed.reserve(size_t(n_vocab));
    for (int32_t i = 0; i < n_vocab; ++i) {
        if (cur_p.data[size_t(i)].logit != -INFINITY) {
            allowed.push_back(cur_p.data[size_t(i)].id);
        }
    }

    llama_set_next_allowed_tokens(ctx, allowed.data(), allowed.size());
}

static common_sampler_accept_info common_sampler_accept_impl(
        struct common_sampler            * gsmpl,
        llama_token                        token,
        bool                               is_generated,
        common_sampler_accept_info       * info) {
    common_sampler_accept_info local;
    local.token = token;
    local.is_generated = is_generated;

    if (!gsmpl) {
        if (info) {
            *info = local;
        }
        return local;
    }

    const auto tm = gsmpl->tm();

    // grammar_should_apply() checks the reasoning budget state, so calculate this before we accept
    const auto accept_grammar = is_generated && grammar_should_apply(gsmpl);
    if (info) {
        local.reasoning_state_before = common_reasoning_budget_get_state(gsmpl->rbudget);
        local.reasoning_state_after = local.reasoning_state_before;
    }

    if (gsmpl->rbudget && is_generated) {
        llama_sampler_accept(gsmpl->rbudget, token);
        if (info) {
            local.reasoning_state_after = common_reasoning_budget_get_state(gsmpl->rbudget);
        }

        // if done, replay end sequence which may contain a grammar trigger
        const bool is_done = common_reasoning_budget_get_state(gsmpl->rbudget) == REASONING_BUDGET_DONE;
        if (gsmpl->grmr && !accept_grammar && is_done) {
            const llama_tokens * end_seq = common_reasoning_budget_get_end_match(gsmpl->rbudget);
            if (end_seq) {
                for (const llama_token end_token : *end_seq) {
                    llama_sampler_accept(gsmpl->grmr, end_token);
                }
            }
        }
    }

    if (gsmpl->grmr && accept_grammar) {
        llama_sampler_accept(gsmpl->grmr, token);
        // 118 - the accepted token moved the grammar: publish the next allowed set
        publish_next_allowed_tokens(gsmpl);
    }

    if (is_phase_program(gsmpl->chain)) {
        auto * phase = static_cast<common_phase_program *>(gsmpl->chain->ctx);
        phase->accepting_generated = is_generated;
    }
    llama_sampler_accept(gsmpl->chain, token);
    update_tool_grammar_phase(gsmpl);

    gsmpl->prev.push_back(token);

    if (info) {
        *info = local;
    }
    return local;
}

void common_sampler_set_fly_gate(struct common_sampler * gsmpl, fly_accept::gate * gate) {
    gsmpl->fly_gate = gate;
}

void common_sampler_accept(struct common_sampler * gsmpl, llama_token token, bool is_generated) {
    common_sampler_accept_impl(gsmpl, token, is_generated, nullptr);
}

common_sampler_accept_info common_sampler_accept_with_info(struct common_sampler * gsmpl, llama_token token, bool is_generated) {
    common_sampler_accept_info info;
    common_sampler_accept_impl(gsmpl, token, is_generated, &info);
    return info;
}

common_sampler_forced_prefix_result common_sampler_grammar_forced_prefix(
        struct common_sampler * gsmpl, size_t max_tokens, llama_tokens & tokens) {
    tokens.clear();

    if (!gsmpl || !gsmpl->grmr || !gsmpl->vocab || common_grammar_value(gsmpl->params.grammar).empty()) {
        return { 0, COMMON_SAMPLER_FORCED_PREFIX_NO_GRAMMAR };
    }

    // LLGuidance's state is external to the GBNF grammar clone path. Do not
    // infer forced transitions from an opaque sampler implementation.
    if (common_grammar_value(gsmpl->params.grammar).compare(0, 11, "%llguidance") == 0) {
        return { 0, COMMON_SAMPLER_FORCED_PREFIX_UNSUPPORTED };
    }
    if (max_tokens == 0) {
        return { 0, COMMON_SAMPLER_FORCED_PREFIX_LIMIT };
    }
    if (max_tokens > tokens.max_size()) {
        return { 0, COMMON_SAMPLER_FORCED_PREFIX_INVALID_LIMIT };
    }

    const int32_t n_vocab_i32 = llama_vocab_n_tokens(gsmpl->vocab);
    if (n_vocab_i32 <= 0) {
        return { 0, COMMON_SAMPLER_FORCED_PREFIX_NO_ALLOWED_TOKENS };
    }
    const size_t n_vocab = static_cast<size_t>(n_vocab_i32);

    // Most reasoning tokens and lazy-tool preambles do not have an active
    // output grammar. Avoid cloning it or allocating a vocabulary mask then.
    if (!llama_sampler_grammar_is_active(gsmpl->grmr) || !grammar_should_apply(gsmpl)) {
        return { 0, COMMON_SAMPLER_FORCED_PREFIX_GRAMMAR_INACTIVE };
    }

    try {

    // Clone only the state that controls grammar activation and transitions.
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> grammar(
            llama_sampler_clone(gsmpl->grmr), llama_sampler_free);
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> rbudget(
            llama_sampler_clone(gsmpl->rbudget), llama_sampler_free);
    if (!grammar || (gsmpl->rbudget && !rbudget)) {
        return { 0, COMMON_SAMPLER_FORCED_PREFIX_UNSUPPORTED };
    }

    std::vector<llama_token_data> candidates;
    if (n_vocab > candidates.max_size()) {
        return { 0, COMMON_SAMPLER_FORCED_PREFIX_INVALID_LIMIT };
    }
    candidates.resize(n_vocab);

    // Reuse the existing accept-state logic against a lightweight, isolated
    // sampler view. It has no active chain or RNG and never touches gsmpl.
    common_sampler probe {
        /* .params  = */ gsmpl->params,
        /* .vocab   = */ gsmpl->vocab,
        /* .grmr    = */ grammar.get(),
        /* .rbudget = */ rbudget.get(),
        /* .chain   = */ nullptr,
        /* .prev    = */ ring_buffer<llama_token>(1),
        /* .cur     = */ {},
        /* .cur_p   = */ {},
        /* .rng     = */ std::mt19937{},
        /* .tool_bias_rule_names = */ {},
        /* .tool_bias_stats = */ {},
    };

    for (size_t depth = 0; depth < max_tokens; ++depth) {
        if (!llama_sampler_grammar_is_active(grammar.get()) || !grammar_should_apply(&probe)) {
            return { tokens.size(), COMMON_SAMPLER_FORCED_PREFIX_GRAMMAR_INACTIVE };
        }

        // Grammar apply mutates logits in place. Reset the full vocabulary on
        // every cloned-state step so a prior mask cannot leak into the next.
        for (size_t i = 0; i < n_vocab; ++i) {
            candidates[i] = { static_cast<llama_token>(i), 0.0f, 0.0f };
        }
        llama_token_data_array mask = { candidates.data(), candidates.size(), -1, false };
        llama_sampler_apply(grammar.get(), &mask);

        // A mask that does not describe the complete original vocabulary
        // cannot prove a singleton. Treat unexpected sampler mutation as an
        // unsupported probe and discard any earlier partial prefix.
        if (!mask.data || mask.size != n_vocab) {
            tokens.clear();
            return { 0, COMMON_SAMPLER_FORCED_PREFIX_UNSUPPORTED };
        }

        llama_token forced = LLAMA_TOKEN_NULL;
        size_t n_allowed = 0;
        for (size_t i = 0; i < mask.size; ++i) {
            const auto & candidate = mask.data[i];
            if (std::isfinite(candidate.logit)) {
                forced = candidate.id;
                if (++n_allowed > 1) {
                    break;
                }
            }
        }

        if (n_allowed == 0) {
            return { tokens.size(), COMMON_SAMPLER_FORCED_PREFIX_NO_ALLOWED_TOKENS };
        }
        if (n_allowed != 1) {
            return { tokens.size(), COMMON_SAMPLER_FORCED_PREFIX_NOT_SINGLETON };
        }

        tokens.push_back(forced);
        if (llama_vocab_is_eog(probe.vocab, forced)) {
            return { tokens.size(), COMMON_SAMPLER_FORCED_PREFIX_EOG };
        }

        common_sampler_accept_impl(&probe, forced, true, nullptr);
    }

    return { tokens.size(), COMMON_SAMPLER_FORCED_PREFIX_LIMIT };
    } catch (const std::bad_alloc &) {
        tokens.clear();
        return { 0, COMMON_SAMPLER_FORCED_PREFIX_ALLOCATION_FAILED };
    } catch (const std::length_error &) {
        tokens.clear();
        return { 0, COMMON_SAMPLER_FORCED_PREFIX_INVALID_LIMIT };
    }
}

void common_sampler_reset(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return;
    }

    gsmpl->reset();
    update_tool_grammar_phase(gsmpl);
}

static bool is_phase_program(const llama_sampler * chain) {
    return chain && chain->iface == &phase_program_iface;
}

void common_sampler_set_phase_program(struct common_sampler * gsmpl,
        const std::map<common_sampler_phase, common_sampler_phase_overrides> & program,
        bool auto_repetition) {
    common_sampler_set_phase_program(gsmpl, program, auto_repetition, false);
}

void common_sampler_set_phase_program(struct common_sampler * gsmpl,
        const std::map<common_sampler_phase, common_sampler_phase_overrides> & program,
        bool auto_repetition, bool follow_tool_grammar) {
    if (!gsmpl || !gsmpl->chain) return;
    common_phase_program * phase = nullptr;
    if (is_phase_program(gsmpl->chain)) {
        phase = (common_phase_program *) gsmpl->chain->ctx;
    } else {
        auto * wrapper = new common_phase_program{};
        wrapper->vocab = gsmpl->vocab;
        wrapper->params = gsmpl->params;
        wrapper->chains[COMMON_SAMPLER_PHASE_DEFAULT] = gsmpl->chain;
        wrapper->auto_repetition = auto_repetition;
        gsmpl->chain = llama_sampler_init(&phase_program_iface, wrapper);
        phase = wrapper;
    }
    phase->program = program;
    phase->auto_repetition = auto_repetition;
    phase->follow_tool_grammar = follow_tool_grammar;
    update_tool_grammar_phase(gsmpl);
}

void common_sampler_set_phase(struct common_sampler * gsmpl, common_sampler_phase phase) {
    if (!gsmpl || !is_phase_program(gsmpl->chain)) return;
    phase_program_set_phase((common_phase_program *) gsmpl->chain->ctx, phase);
}

common_sampler_phase common_sampler_get_phase(const struct common_sampler * gsmpl) {
    if (!gsmpl || !is_phase_program(gsmpl->chain)) return COMMON_SAMPLER_PHASE_DEFAULT;
    return ((const common_phase_program *) gsmpl->chain->ctx)->active;
}

struct common_sampler * common_sampler_clone(common_sampler * gsmpl) {
    if (!gsmpl) return nullptr;
    size_t candidate_offset = 0;
    if (gsmpl->cur_p.data) {
        const auto begin = reinterpret_cast<uintptr_t>(gsmpl->cur.data());
        const auto data = reinterpret_cast<uintptr_t>(gsmpl->cur_p.data);
        if (data < begin || (data - begin) % sizeof(llama_token_data) != 0) return nullptr;
        candidate_offset = (data - begin) / sizeof(llama_token_data);
        if (candidate_offset > gsmpl->cur.size() ||
                gsmpl->cur_p.size > gsmpl->cur.size() - candidate_offset) return nullptr;
    }
    // Hold every child until all parameter/history/candidate copies succeed.
    // The completed common sampler then becomes their sole owner.
    using sampler_ptr = std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>;
    sampler_ptr grammar(llama_sampler_clone(gsmpl->grmr), llama_sampler_free);
    sampler_ptr budget(llama_sampler_clone(gsmpl->rbudget), llama_sampler_free);
    sampler_ptr chain(llama_sampler_clone(gsmpl->chain), llama_sampler_free);
    if ((gsmpl->grmr && !grammar) || (gsmpl->rbudget && !budget) || !chain) return nullptr;
    common_sampler_ptr cloned(new common_sampler {
        /* .params  = */ gsmpl->params,
        /* .vocab   = */ gsmpl->vocab,
        /* .grmr    = */ grammar.get(),
        /* .rbudget = */ budget.get(),
        /* .chain   = */ chain.get(),
        /* .prev    = */ gsmpl->prev,
        /* .cur     = */ gsmpl->cur,
        /* .cur_p   = */ gsmpl->cur_p,
        /* .rng     = */ gsmpl->rng,
        /* .fly_gate = */ gsmpl->fly_gate,
        /* .tool_bias_rule_names = */ gsmpl->tool_bias_rule_names,
        /* .tool_bias_stats = */ gsmpl->tool_bias_stats,
    });
    grammar.release();
    budget.release();
    chain.release();
    cloned->cur_p.data = gsmpl->cur_p.data && !cloned->cur.empty()
            ? cloned->cur.data() + candidate_offset : nullptr;
    cloned->t_total_us = gsmpl->t_total_us;
    return cloned.release();
}

void common_sampler_copy(const common_sampler * src, common_sampler * dst) {
    if (!src || !dst || src == dst) {
        return;
    }

    GGML_ASSERT((src->grmr == nullptr) == (dst->grmr == nullptr));
    GGML_ASSERT((src->rbudget == nullptr) == (dst->rbudget == nullptr));

    llama_sampler_copy(src->grmr,    dst->grmr);
    llama_sampler_copy(src->rbudget, dst->rbudget);
    llama_sampler_copy(src->chain,   dst->chain);

    dst->params     = src->params;
    dst->prev       = src->prev;
    dst->cur        = src->cur;
    dst->cur_p      = src->cur_p;
    dst->cur_p.data = src->cur_p.data ? dst->cur.data() : nullptr; // re-point to dst's buffer
    dst->rng        = src->rng;
    dst->tool_bias_rule_names = src->tool_bias_rule_names;
    dst->tool_bias_stats = src->tool_bias_stats;
    dst->t_total_us = src->t_total_us;
}

int common_sampler_effective_top_k(const common_sampler * gsmpl) {
    if (gsmpl == nullptr || gsmpl->params.n_probs != 0 || gsmpl->params.samplers.empty()) {
        return 0; // unknown: leave consumers ungated
    }
    const common_params_sampling & p = gsmpl->params;
    const bool greedy =
            (p.samplers.back() == COMMON_SAMPLER_TYPE_TEMPERATURE && p.temp == 0.0f && p.dynatemp_range == 0.0f) ||
            (p.samplers.back() == COMMON_SAMPLER_TYPE_TOP_K && p.top_k == 1);
    return greedy ? 1 : p.top_k;
}

void common_perf_print(const struct llama_context * ctx, const struct common_sampler * gsmpl) {
    // TODO: measure grammar performance

    const double t_sampling_ms = gsmpl ? 1e-3*gsmpl->t_total_us : 0;

    llama_perf_sampler_data data_smpl;
    llama_perf_context_data data_ctx;

    memset(&data_smpl, 0, sizeof(data_smpl));
    memset(&data_ctx,  0, sizeof(data_ctx));

    if (gsmpl) {
        auto & data = data_smpl;

        data = llama_perf_sampler(gsmpl->chain);

        // note: the sampling time includes the samplers time + extra time spent in common/sampling
        LOG_INF("%s:    sampling time = %10.2f ms\n", __func__, t_sampling_ms);
        LOG_INF("%s:    samplers time = %10.2f ms / %5d tokens\n", __func__, data.t_sample_ms, data.n_sample);
    }

    if (ctx) {
        auto & data = data_ctx;

        data = llama_perf_context(ctx);

        const double t_end_ms = 1e-3 * ggml_time_us();

        const double t_total_ms = t_end_ms - data.t_start_ms;
        const double t_unacc_ms = t_total_ms - (t_sampling_ms + data.t_p_eval_ms + data.t_eval_ms);
        const double t_unacc_pc = 100.0 * t_unacc_ms /  t_total_ms;

        LOG_INF("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
        LOG_INF("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
        LOG_INF("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
                __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
        LOG_INF("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
        LOG_INF("%s: unaccounted time = %10.2f ms / %5.1f %%      (total - sampling - prompt eval - eval) / (total)\n", __func__, t_unacc_ms, t_unacc_pc);
        LOG_INF("%s:    graphs reused = %10d\n", __func__, data.n_reused);
        LOG_INF("%s:   graph reallocs = %10d    / %5d        (same size) / (changed size)\n", __func__, data.n_reallocs_same, data.n_reallocs_diff);

        common_memory_breakdown_print(ctx);
    }
}

struct llama_sampler * common_sampler_get(const struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return nullptr;
    }

    return gsmpl->chain;
}

bool common_sampler_force_reasoning_end(struct common_sampler * gsmpl, bool include_message) {
    if (!gsmpl) {
        return false;
    }

    return common_reasoning_budget_force_end(gsmpl->rbudget, include_message);
}

llama_token common_sampler_sample(struct common_sampler * gsmpl, struct llama_context * ctx, int idx, bool grammar_first) {
    llama_synchronize(ctx);

    // 118 - remember the context that produced these logits: the allowed set is
    // published to it once the sampled token is accepted.
    gsmpl->last_ctx = ctx;

    // start measuring sampling time after the llama_context synchronization in order to not measure any ongoing async operations
    const auto tm = gsmpl->tm();

    llama_token id = LLAMA_TOKEN_NULL;

    auto & grmr  = gsmpl->grmr;
    auto & rbudget = gsmpl->rbudget;
    auto & chain = gsmpl->chain;
    auto & cur_p = gsmpl->cur_p; // initialized by set_logits

    gsmpl->set_logits(ctx, idx);
    spec_trace_distribution("target", ctx, idx, cur_p, LLAMA_TOKEN_NULL);

    // Check if a backend sampler has already sampled a token in which case we
    // return that token id directly.
    {
        id = llama_get_sampled_token_ith(ctx, idx);

        if (id != LLAMA_TOKEN_NULL) {
            LOG_DBG("%s: Backend sampler selected token: '%d'. Will not run any CPU samplers\n", __func__, id);

            GGML_ASSERT(!gsmpl->grmr    && "using grammar in combination with backend sampling is not supported");
            GGML_ASSERT(!gsmpl->rbudget && "using reasoning budget in combination with backend sampling is not supported");

            for (size_t i = 0; i < cur_p.size; ++i) {
                if (cur_p.data[i].id == id) {
                    cur_p.selected = i;
                    break;
                }
            }

            return id;
        }
    }

    // apply reasoning budget first
    llama_sampler_apply(rbudget, &cur_p);

    // Soft tool routing is attached to named grammar transitions. It is applied
    // before the regular sampler chain but leaves grammar masks and all other
    // tokens untouched.
    if (grammar_should_apply(gsmpl)) {
        const size_t biased = llama_sampler_apply_tool_name_bias(grmr, &cur_p);
        if (biased > 0) {
            ++gsmpl->tool_bias_stats.applications;
            gsmpl->tool_bias_stats.candidate_tokens_scanned += cur_p.size;
            gsmpl->tool_bias_stats.candidate_tokens_biased += biased;
        }
    }

    if (grammar_first && grammar_should_apply(gsmpl)) {
        llama_sampler_apply(grmr, &cur_p);
    }

    // Snapshot the pre-truncation distribution for entropy probes.
    gsmpl->capture_raw_top();

    llama_sampler_apply(chain, &cur_p);

    id = cur_p.data[cur_p.selected].id;

    if (common_sampler_force_reasoning_end_on_eog(gsmpl, id)) {
        gsmpl->set_logits(ctx, idx);
        llama_sampler_apply(rbudget, &cur_p);
        llama_sampler_apply(chain, &cur_p);
        GGML_ASSERT(cur_p.selected != -1 && "no selected token during reasoning-end repair");
        id = cur_p.data[cur_p.selected].id;
    }

    if (grammar_first || !grammar_should_apply(gsmpl)) {
        return id;
    }

    // check if it the sampled token fits the grammar (grammar-based rejection sampling)
    {
        llama_token_data       single_token_data       = { id, 1.0f, 0.0f };
        llama_token_data_array single_token_data_array = { &single_token_data, 1, -1, false };

        llama_sampler_apply(grmr, &single_token_data_array);

        const bool is_valid = single_token_data_array.data[0].logit != -INFINITY;
        if (is_valid) {
            return id;
        }
    }

    // resampling:
    // if the token is not valid, sample again, but first apply the grammar sampler and then the sampling chain
    gsmpl->set_logits(ctx, idx);

    llama_sampler_apply(rbudget,  &cur_p);

    if (grammar_should_apply(gsmpl)) {
        const size_t biased = llama_sampler_apply_tool_name_bias(grmr, &cur_p);
        if (biased > 0) {
            ++gsmpl->tool_bias_stats.applications;
            gsmpl->tool_bias_stats.candidate_tokens_scanned += cur_p.size;
            gsmpl->tool_bias_stats.candidate_tokens_biased += biased;
        }
    }

    if (grammar_should_apply(gsmpl)) {
        llama_sampler_apply(grmr,  &cur_p);
    }

    // Snapshot the pre-truncation distribution for entropy probes.
    gsmpl->capture_raw_top();

    llama_sampler_apply(chain, &cur_p);

    GGML_ASSERT(cur_p.selected != -1 && "no selected token during sampling - check your sampling configuration");

    id = cur_p.data[cur_p.selected].id;

    return id;
}

bool common_sampler_can_verify_greedily(const common_sampler & sampler) {
    const auto & p = sampler.params;
    if (sampler.grmr || sampler.rbudget || p.backend_sampling || p.n_probs != 0 ||
            p.temp != 0.0f || p.dynatemp_range != 0.0f || p.mirostat != 0 ||
            p.samplers.empty() || p.samplers.back() != COMMON_SAMPLER_TYPE_TEMPERATURE ||
            !std::all_of(p.logit_bias.begin(), p.logit_bias.end(),
                    [](const llama_logit_bias & bias) { return bias.bias == 0.0f || bias.bias == -INFINITY; })) {
        return false;
    }
    return std::all_of(p.samplers.begin(), p.samplers.end(), [&](common_sampler_type type) {
        switch (type) {
            case COMMON_SAMPLER_TYPE_TOP_K:
            case COMMON_SAMPLER_TYPE_TEMPERATURE:
                return true;
            case COMMON_SAMPLER_TYPE_TOP_H:
                return p.top_h > 0.0f && p.top_h <= 1.0f;
            case COMMON_SAMPLER_TYPE_TOP_P:
                return p.top_p > 0.0f && p.top_p <= 1.0f;
            case COMMON_SAMPLER_TYPE_MIN_P:
                return p.min_p >= 0.0f && p.min_p <= 1.0f;
            case COMMON_SAMPLER_TYPE_PENALTIES:
                return p.penalty_repeat == 1.0f && p.penalty_freq == 0.0f && p.penalty_present == 0.0f;
            case COMMON_SAMPLER_TYPE_DRY:
                return p.dry_multiplier == 0.0f;
            case COMMON_SAMPLER_TYPE_TOP_N_SIGMA:
                return p.top_n_sigma < 0.0f;
            case COMMON_SAMPLER_TYPE_TYPICAL_P:
                return p.typ_p >= 1.0f;
            case COMMON_SAMPLER_TYPE_XTC:
                return p.xtc_probability == 0.0f;
            default:
                return false;
        }
    });
}

std::vector<llama_token> common_sampler_sample_and_accept_n(
        struct common_sampler * gsmpl,
        struct llama_context  * ctx,
        const std::vector<int> & idxs,
        const llama_tokens    & draft,
        bool                    grammar_first,
        const common_sampler_accept_callback & on_accept,
        bool                    allow_greedy_verification) {
    GGML_ASSERT(idxs.size() == draft.size() + 1 && "idxs.size() must be draft.size() + 1");

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    auto accept = [&](llama_token id) {
        if (on_accept) {
            const auto info = common_sampler_accept_with_info(gsmpl, id, true);
            result.push_back(id);
            return on_accept(info);
        }

        common_sampler_accept(gsmpl, id, true);
        result.push_back(id);
        return true;
    };
    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    const bool verify_greedily = allow_greedy_verification && common_sampler_can_verify_greedily(*gsmpl);
    const int32_t n_vocab = verify_greedily ? llama_vocab_n_tokens(vocab) : 0;
    int32_t n_suppressed = 0;
    const llama_token * suppressed = verify_greedily ? llama_vocab_get_suppress_tokens(vocab, &n_suppressed) : nullptr;
    const auto allowed = [&](llama_token id) {
        return id != LLAMA_TOKEN_NULL &&
            (n_suppressed == 0 || std::find(suppressed, suppressed + n_suppressed, id) == suppressed + n_suppressed) &&
            std::none_of(gsmpl->params.logit_bias.begin(), gsmpl->params.logit_bias.end(),
                    [&](const llama_logit_bias & bias) { return bias.token == id && bias.bias == -INFINITY; });
    };
    auto sample = [&](int index) {
        if (verify_greedily) {
            const llama_token compact = llama_get_compact_greedy_ith(ctx, index);
            if (allowed(compact)) {
                LOG_DBGV(5, "DFlash compact greedy verification used\n");
                return compact;
            }
            const float * logits = llama_get_logits_ith(ctx, index);
            GGML_ASSERT(logits != nullptr);
            llama_token best = LLAMA_TOKEN_NULL;
            float max_logit = -INFINITY;
            bool ambiguous = false;
            for (llama_token id = 0; id < n_vocab; ++id) {
                const float logit = logits[id];
                if (std::isnan(logit)) {
                    best = LLAMA_TOKEN_NULL;
                    break;
                }
                if (logit > max_logit) {
                    max_logit = logit;
                    best = id;
                    ambiguous = false;
                } else if (logit == max_logit) {
                    ambiguous = true;
                }
            }
            // Keep sampler tie-breaking and honor masks that exclude the winner.
            if (!ambiguous && std::isfinite(max_logit) && allowed(best)) {
                return best;
            }
        }
        return common_sampler_sample(gsmpl, ctx, index, grammar_first);
    };

    size_t i = 0;
    for (; i < draft.size(); i++) {
        g_spec_trace_row.verify = true;
        g_spec_trace_row.vpos   = (int) i;
        g_spec_trace_row.draft  = draft[i];
        const llama_token id = sample(idxs[i]);
        g_spec_trace_row.verify = false;
        g_spec_trace_row.vpos   = -1;
        g_spec_trace_row.draft  = LLAMA_TOKEN_NULL;

        llama_token to_accept = id;
        bool loose = false;
        if (draft[i] != id && gsmpl->fly_gate != nullptr && gsmpl->fly_gate->is_enabled()) {
            // The post-chain candidate set is the target distribution available
            // to the verifier. FLy compares the draft against it.
            const auto * cand = common_sampler_get_candidates(gsmpl, false);
            double p_top = 1e-12;
            double p_draft = 1e-12;
            double entropy = 0.0;
            if (cand != nullptr) {
                for (size_t c = 0; c < cand->size; ++c) {
                    const double p = std::max<double>(cand->data[c].p, 0.0);
                    if (cand->data[c].id == id) p_top = std::max(p, 1e-12);
                    if (cand->data[c].id == draft[i]) p_draft = std::max(p, 1e-12);
                    if (p > 0.0) entropy -= p * std::log(p);
                }
            }
            fly_accept::position pos;
            pos.draft_token = draft[i];
            pos.target_top1 = id;
            pos.logprob_target_top1 = std::log(p_top);
            pos.logprob_draft = std::log(p_draft);
            pos.entropy_nats = entropy;
            pos.is_protected = llama_vocab_is_eog(vocab, draft[i]) || llama_vocab_is_control(vocab, draft[i]);
            const auto decision = gsmpl->fly_gate->evaluate(pos);
            if (decision.result == fly_accept::verdict::LooseAccept) {
                to_accept = draft[i];
                loose = true;
            }
        }

        if (spec_trace_enabled()) {
            std::fprintf(stderr, "SPECTRACE decision i=%zu draft=%d target=%d to_accept=%d loose=%d\n",
                    i, draft[i], id, to_accept, (int) loose);
            std::fflush(stderr);
        }

        if (!accept(to_accept)) {
            break;
        }

        // do not accept draft tokens after an EOG - they are not output but would stay in the context
        // on replay the last token is from the target and can be EOG, so a trailing EOG is still accepted
        if (!loose && (draft[i] != id || (llama_vocab_is_eog(vocab, id) && i + 1 < draft.size()))) {
            break;
        }
    }

    if (i == draft.size()) {
        const llama_token id = sample(idxs[i]);

        (void) accept(id);
    }

    return result;
}

static float prob_of(const llama_token_data * data, size_t n, llama_token id) {
    for (size_t k = 0; k < n; ++k) {
        if (data[k].id == id) {
            return data[k].p;
        }
    }
    return 0.0f;
}

// Accept a drafted token with probability min(1, p/q), else draw from norm(max(0, p - q)).
// Preserves the target distribution exactly, and accepts more often than matching does when the
// draft samples instead of taking its argmax.
std::vector<llama_token> common_sampler_sample_and_accept_n_rejection(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, const std::vector<std::vector<llama_token_data>> & draft_q, bool grammar_first, const common_sampler_accept_callback & on_accept) {
    GGML_ASSERT(idxs.size()    == draft.size() + 1 && "idxs.size() must be draft.size() + 1");
    GGML_ASSERT(draft_q.size() == draft.size() && "draft_q must have one entry per draft token");

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    // draws come from the sampler's own stream, so they stay independent of what was drafted
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    std::vector<llama_token_data> residual;

    std::vector<llama_token_data> cand; // candidate array masked by the grammar, if there is one

    auto accept = [&](llama_token id) {
        const auto info = common_sampler_accept_with_info(gsmpl, id, true);
        result.push_back(id);
        return !on_accept || on_accept(info);
    };

    size_t i = 0;
    for (; i < draft.size(); i++) {
        // leaves the target distribution in the candidate array
        const llama_token id_tgt = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        const auto * cur_p = common_sampler_get_candidates(gsmpl, true);
        const auto & q     = draft_q[i];

        const bool masked = !grammar_first && grammar_should_apply(gsmpl);
        if (masked) {
            cand.assign(cur_p->data, cur_p->data + cur_p->size);
            llama_token_data_array arr = { cand.data(), cand.size(), -1, false };
            llama_sampler_apply(gsmpl->grmr, &arr);
        }

        // a candidate the grammar rejects carries no probability, whatever the target thinks
        auto p_raw = [&](size_t k) {
            return masked && cand[k].logit == -INFINITY ? 0.0f : cur_p->data[k].p;
        };

        // masking drops probability mass, so rescale what is left or the residual is over-weighted
        float p_sum = 0.0f;
        if (masked) {
            for (size_t k = 0; k < cur_p->size; ++k) {
                p_sum += p_raw(k);
            }
        }

        const float p_norm = masked && p_sum > 0.0f ? 1.0f/p_sum : 1.0f;

        auto p_of = [&](size_t k) {
            return p_raw(k)*p_norm;
        };

        // q_x is never 0 for a token the draft produced, but guard the divide
        const float q_x = prob_of(q.data(), q.size(), draft[i]);

        float p_x = 0.0f;
        for (size_t k = 0; k < cur_p->size; ++k) {
            if (cur_p->data[k].id == draft[i]) {
                p_x = p_of(k);
                break;
            }
        }

        if (q_x > 0.0f && (p_x >= q_x || uni(gsmpl->rng) < p_x / q_x)) {
            if (!accept(draft[i])) {
                break;
            }
            continue;
        }

        // rejected: tokens outside q's support keep all of p
        residual.clear();
        float sum = 0.0f;
        for (size_t k = 0; k < cur_p->size; ++k) {
            const float r = p_of(k) - prob_of(q.data(), q.size(), cur_p->data[k].id);
            if (r > 0.0f) {
                residual.push_back({ cur_p->data[k].id, 0.0f, r });
                sum += r;
            }
        }

        llama_token id = id_tgt;
        if (sum > 0.0f) {
            float u = uni(gsmpl->rng) * sum;
            id = residual.back().id;
            for (const auto & e : residual) {
                u -= e.p;
                if (u <= 0.0f) {
                    id = e.id;
                    break;
                }
            }
        }

        (void) accept(id);

        break;
    }

    if (i == draft.size()) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        (void) accept(id);
    }

    return result;
}

std::vector<llama_token> common_sampler_sample_and_accept_n(
        struct common_sampler * gsmpl,
        struct llama_context  * ctx,
        const llama_tokens    & draft,
        bool                    grammar_first,
        const common_sampler_accept_callback & on_accept) {
    std::vector<int> idxs(draft.size() + 1);
    for (size_t i = 0; i < idxs.size(); ++i) {
        idxs[i] = i;
    }

    return common_sampler_sample_and_accept_n(gsmpl, ctx, idxs, draft, grammar_first, on_accept);
}

uint32_t common_sampler_get_seed(const struct common_sampler * gsmpl) {
    return llama_sampler_get_seed(gsmpl->chain);
}

bool common_sampler_reasoning_budget_force(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return false;
    }

    return common_reasoning_budget_force(gsmpl->rbudget);
}

// helpers

llama_token_data_array * common_sampler_get_raw_candidates(struct common_sampler * gsmpl) {
    return &gsmpl->raw_top_p;
}

llama_token_data_array * common_sampler_get_candidates(struct common_sampler * gsmpl, bool do_sort) {
    const auto tm = gsmpl->tm();

    auto * res = &gsmpl->cur_p;

    if (do_sort && !res->sorted) {
        // remember the selected token before sorting
        const llama_token id = res->data[res->selected].id;

        std::sort(res->data, res->data + res->size, [](const llama_token_data & a, const llama_token_data & b) {
            return a.p > b.p;
        });

        // restore the selected token after sorting
        for (size_t i = 0; i < res->size; ++i) {
            if (res->data[i].id == id) {
                res->selected = i;
                break;
            }
        }

        res->sorted = true;
    }

    return res;
}

llama_token common_sampler_last(const struct common_sampler * gsmpl) {
    return gsmpl->prev.rat(0);
}

std::string common_sampler_print(const struct common_sampler * gsmpl) {
    std::string result = "logits ";

    for (int i = 0; i < llama_sampler_chain_n(gsmpl->chain); i++) {
        const auto * smpl = llama_sampler_chain_get(gsmpl->chain, i);
        result += std::string("-> ");
        result += std::string(llama_sampler_name(smpl)) + " ";
    }

    return result;
}

std::string common_sampler_prev_str(common_sampler * gsmpl, llama_context * ctx_main, int n) {
    n = std::min(n, (int) gsmpl->prev.size());

    if (n <= 0) {
        return "";
    }

    std::string result;
    result.reserve(8*n); // 8 is the average length of a token [citation needed], TODO: compute this from the vocab

    for (int i = n - 1; i >= 0; i--) {
        const llama_token id = gsmpl->prev.rat(i);

        GGML_ASSERT(id != LLAMA_TOKEN_NULL && "null token in the sampling history - should not happen");

        result += common_token_to_piece(ctx_main, id);
    }

    return result;
}

char common_sampler_type_to_chr(enum common_sampler_type cnstr) {
    switch (cnstr) {
        case COMMON_SAMPLER_TYPE_DRY:         return 'd';
        case COMMON_SAMPLER_TYPE_TOP_K:       return 'k';
        case COMMON_SAMPLER_TYPE_TOP_H:       return 'h';
        case COMMON_SAMPLER_TYPE_TYPICAL_P:   return 'y';
        case COMMON_SAMPLER_TYPE_TOP_P:       return 'p';
        case COMMON_SAMPLER_TYPE_TOP_N_SIGMA: return 's';
        case COMMON_SAMPLER_TYPE_MIN_P:       return 'm';
        case COMMON_SAMPLER_TYPE_TEMPERATURE: return 't';
        case COMMON_SAMPLER_TYPE_XTC:         return 'x';
        case COMMON_SAMPLER_TYPE_INFILL:      return 'i';
        case COMMON_SAMPLER_TYPE_PENALTIES:   return 'e';
        case COMMON_SAMPLER_TYPE_ADAPTIVE_P:  return 'a';
        default : return '?';
    }
}

std::string common_sampler_type_to_str(enum common_sampler_type cnstr) {
    switch (cnstr) {
        case COMMON_SAMPLER_TYPE_DRY:         return "dry";
        case COMMON_SAMPLER_TYPE_TOP_K:       return "top_k";
        case COMMON_SAMPLER_TYPE_TOP_H:       return "top_h";
        case COMMON_SAMPLER_TYPE_TYPICAL_P:   return "typ_p";
        case COMMON_SAMPLER_TYPE_TOP_P:       return "top_p";
        case COMMON_SAMPLER_TYPE_TOP_N_SIGMA: return "top_n_sigma";
        case COMMON_SAMPLER_TYPE_MIN_P:       return "min_p";
        case COMMON_SAMPLER_TYPE_TEMPERATURE: return "temperature";
        case COMMON_SAMPLER_TYPE_XTC:         return "xtc";
        case COMMON_SAMPLER_TYPE_INFILL:      return "infill";
        case COMMON_SAMPLER_TYPE_PENALTIES:   return "penalties";
        case COMMON_SAMPLER_TYPE_ADAPTIVE_P:  return "adaptive_p";
        case COMMON_SAMPLER_TYPE_POOL_DPP:    return "pool_dpp";
        case COMMON_SAMPLER_TYPE_ESAMP:       return "esamp";
        default : return "";
    }
}

std::vector<common_sampler_type> common_sampler_types_from_names(const std::vector<std::string> & names) {
    // sampler names can be written multiple ways; generate aliases from canonical names
    static const auto sampler_name_map = []{
        // canonical sampler name mapping
        std::unordered_map<std::string, common_sampler_type> canonical_name_map {
            { "dry",         COMMON_SAMPLER_TYPE_DRY         },
            { "top_k",       COMMON_SAMPLER_TYPE_TOP_K       },
            { "top_h",       COMMON_SAMPLER_TYPE_TOP_H       },
            { "top_p",       COMMON_SAMPLER_TYPE_TOP_P       },
            { "top_n_sigma", COMMON_SAMPLER_TYPE_TOP_N_SIGMA },
            { "typ_p",       COMMON_SAMPLER_TYPE_TYPICAL_P   },
            { "min_p",       COMMON_SAMPLER_TYPE_MIN_P       },
            { "temperature", COMMON_SAMPLER_TYPE_TEMPERATURE },
            { "xtc",         COMMON_SAMPLER_TYPE_XTC         },
            { "infill",      COMMON_SAMPLER_TYPE_INFILL      },
            { "penalties",   COMMON_SAMPLER_TYPE_PENALTIES   },
            { "adaptive_p",  COMMON_SAMPLER_TYPE_ADAPTIVE_P  },
            { "pool_dpp",    COMMON_SAMPLER_TYPE_POOL_DPP    },
            { "esamp",       COMMON_SAMPLER_TYPE_ESAMP       }
        };
        std::unordered_map<std::string, common_sampler_type> alias_name_map;
        for (const auto & entry : canonical_name_map) {
            const std::string & canonical = entry.first;
            if (canonical.find('_') == std::string::npos) {
                continue;
            }
            // kebab-case: "top-k", "min-p", etc.
            {
                std::string kebab_case = canonical;
                std::replace(kebab_case.begin(), kebab_case.end(), '_', '-');
                alias_name_map.insert({kebab_case, entry.second});
            }
            // no dash: "topk", "minp", etc.
            {
                std::string no_dash = canonical;
                no_dash.erase(std::remove(no_dash.begin(), no_dash.end(), '_'), no_dash.end());
                alias_name_map.insert({no_dash, entry.second});
            }
        }
        // misc. aliases
        alias_name_map.insert({"nucleus", COMMON_SAMPLER_TYPE_TOP_P});
        alias_name_map.insert({"temp",    COMMON_SAMPLER_TYPE_TEMPERATURE});
        alias_name_map.insert({"typ",     COMMON_SAMPLER_TYPE_TYPICAL_P});
        // include aliases + canonical names in the complete mapping
        alias_name_map.merge(canonical_name_map);
        return alias_name_map;
    }();

    std::vector<common_sampler_type> samplers;
    samplers.reserve(names.size());

    for (const auto & name : names) {
        std::string name_lower = name;
        std::transform(name_lower.begin(), name_lower.end(), name_lower.begin(), ::tolower);
        auto sampler = sampler_name_map.find(name_lower);
        if (sampler != sampler_name_map.end()) {
            samplers.push_back(sampler->second);
            continue;
        }
        LOG_WRN("%s: unable to match sampler by name '%s'\n", __func__, name_lower.c_str());
    }

    return samplers;
}

std::vector<common_sampler_type> common_sampler_types_from_chars(const std::string & chars) {
    std::unordered_map<char, common_sampler_type> sampler_name_map = {
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_DRY),         COMMON_SAMPLER_TYPE_DRY },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_K),       COMMON_SAMPLER_TYPE_TOP_K },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_H),       COMMON_SAMPLER_TYPE_TOP_H },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TYPICAL_P),   COMMON_SAMPLER_TYPE_TYPICAL_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_P),       COMMON_SAMPLER_TYPE_TOP_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_N_SIGMA), COMMON_SAMPLER_TYPE_TOP_N_SIGMA },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_MIN_P),       COMMON_SAMPLER_TYPE_MIN_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TEMPERATURE), COMMON_SAMPLER_TYPE_TEMPERATURE },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_XTC),         COMMON_SAMPLER_TYPE_XTC },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_INFILL),      COMMON_SAMPLER_TYPE_INFILL },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_PENALTIES),   COMMON_SAMPLER_TYPE_PENALTIES },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_ADAPTIVE_P),  COMMON_SAMPLER_TYPE_ADAPTIVE_P },
    };

    std::vector<common_sampler_type> samplers;
    samplers.reserve(chars.size());

    for (const auto & c : chars) {
        const auto sampler = sampler_name_map.find(c);
        if (sampler != sampler_name_map.end()) {
            samplers.push_back(sampler->second);
        } else {
            LOG_WRN("%s: unable to match sampler by char '%c'\n", __func__, c);
        }
    }

    return samplers;
}

void common_sampling_add_preserved_tokens(common_params_sampling & sampling, const llama_vocab * vocab, const std::vector<std::string> & tokens) {
    GGML_ASSERT(vocab != nullptr);
    for (const auto & t : tokens) {
        auto ids = common_tokenize(vocab, t, false, true);
        if (ids.size() == 1) {
            sampling.preserved_tokens.insert(ids[0]);
        }
    }
}

void common_sampling_add_grammar_triggers(common_params_sampling & sampling, const llama_vocab * vocab, std::vector<common_grammar_trigger> triggers) {
    GGML_ASSERT(vocab != nullptr);
    for (auto & trigger : triggers) {
        if (trigger.type == COMMON_GRAMMAR_TRIGGER_TYPE_WORD) {
            const auto & word = trigger.value;
            auto ids = common_tokenize(vocab, word, false, true);
            if (ids.size() == 1) {
                auto token = ids[0];
                if (std::find(sampling.preserved_tokens.begin(), sampling.preserved_tokens.end(), (llama_token) token) == sampling.preserved_tokens.end()) {
                    throw std::runtime_error("Grammar trigger word should be marked as preserved token: " + word);
                }
                common_grammar_trigger token_trigger;
                token_trigger.type  = COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN;
                token_trigger.value = word;
                token_trigger.token = token;
                sampling.grammar_triggers.push_back(std::move(token_trigger));
            } else {
                sampling.grammar_triggers.push_back({COMMON_GRAMMAR_TRIGGER_TYPE_WORD, word});
            }
        } else {
            sampling.grammar_triggers.push_back(std::move(trigger));
        }
    }
    if (sampling.grammar_lazy && sampling.grammar_triggers.empty()) {
        throw std::runtime_error("Error: no triggers set for lazy grammar!");
    }
}
