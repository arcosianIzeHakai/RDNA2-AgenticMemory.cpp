#include "speculative.h"
#include "speculative-replay.h"

#include "common.h"
#include "ggml.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "log.h"
#include "bitplane.h"
#include "ngram-cache.h"
#include "ngram-map.h"
#include "ngram-mod.h"
#include "sampling.h"
#include "goose-adjacency.h"
#include "jacobi-lookahead.h"
#include "knapspec.h"
#include "suffix-automaton.h"
#include "../src/llama-ext.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <random>
#include <cinttypes>

#define SPC_DBG(fmt, ...) LOG_DBG("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_TRC(fmt, ...) LOG_TRC("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_INF(fmt, ...) LOG_INF("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_WRN(fmt, ...) LOG_WRN("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_ERR(fmt, ...) LOG_ERR("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_CNT(fmt, ...) LOG_CNT(""              fmt,               __VA_ARGS__)

#define SPEC_VOCAB_MAX_SIZE_DIFFERENCE  128
#define SPEC_VOCAB_CHECK_START_TOKEN_ID 5

// Rebuild seq_id's draft sampler at the target's temperature: rejection weighs q against p, so
// both have to sample alike. Only temp and seed carry over; the draft keeps its own top_k.
static void spec_retune(
        std::vector<common_sampler_ptr> & smpls,
        std::vector<common_params_sampling> & cfg,
        const llama_model * model,
        llama_seq_id seq_id,
        float temp,
        uint32_t seed) {
    if (cfg.size() != smpls.size()) {
        const size_t n_old = cfg.size();
        cfg.resize(smpls.size());

        // the initial sampler has no temperature, so no request may match the cache and skip a rebuild
        for (size_t i = n_old; i < cfg.size(); ++i) {
            cfg[i].temp = NAN;
        }
    }

    auto & cur = cfg[seq_id];

    if (cur.temp == temp && cur.seed == seed) {
        return;
    }

    cur.temp = temp;
    cur.seed = seed;

    common_params_sampling sparams;
    sparams.no_perf  = false;
    sparams.top_k    = 10;
    sparams.temp     = cur.temp;
    // must be explicit, the default reseeds at random; mixed so it differs from the target's
    sparams.seed     = cur.seed == LLAMA_DEFAULT_SEED ? cur.seed : cur.seed ^ 0x85ebca6bu;
    sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TEMPERATURE };

    smpls[seq_id].reset(common_sampler_init(model, sparams));
}

const std::map<std::string, common_speculative_type> common_speculative_type_from_name_map = {
    {"none",           COMMON_SPECULATIVE_TYPE_NONE},
    {"draft-simple",   COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE},
    {"draft-eagle3",   COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3},
    {"draft-mtp",      COMMON_SPECULATIVE_TYPE_DRAFT_MTP},
    {"draft-dflash",   COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH},
    {"draft-dspark",   COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK},
    {"draft-dflash2",  COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2},
    {"draft-lilicorr", COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR},
    {"ngram-simple",   COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
    {"ngram-map-k",    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
    {"ngram-map-k4v",  COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
    {"ngram-mod",      COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
    {"ngram-cache",    COMMON_SPECULATIVE_TYPE_NGRAM_CACHE},
    {"grammar-forced", COMMON_SPECULATIVE_TYPE_GRAMMAR_FORCED},
    {"archive-suffix", COMMON_SPECULATIVE_TYPE_ARCHIVE_SUFFIX},
    {"replay-memo",    COMMON_SPECULATIVE_TYPE_REPLAY_MEMO},
    {"sssd",           COMMON_SPECULATIVE_TYPE_SSSD},
    {"bitplane",       COMMON_SPECULATIVE_TYPE_BITPLANE},
    {"jacobi",         COMMON_SPECULATIVE_TYPE_JACOBI},
    {"goose",          COMMON_SPECULATIVE_TYPE_GOOSE},
    {"knapspec",       COMMON_SPECULATIVE_TYPE_KNAPSPEC}
};

static std::string common_speculative_get_devices_str(const std::vector<ggml_backend_dev_t> & devices) {
    std::string result;
    for (size_t i = 0; i < devices.size(); i++) {
        if (devices[i] == nullptr) {
            continue;
        }
        if (!result.empty()) result += ", ";
        result += ggml_backend_dev_name(devices[i]);
    }
    return result.empty() ? "default" : result;
}

struct common_speculative_config {
    common_speculative_type type;
    common_params_speculative params;

    common_speculative_config(common_speculative_type t,
            const common_params_speculative & p = common_params_speculative{}) : type(t), params(p) {}
};

bool common_speculative_are_compatible(
    const llama_model * model_tgt,
    const llama_model * model_dft) {
    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);

    const auto vocab_type_tgt = llama_vocab_type(vocab_tgt);
    SPC_DBG("vocab_type tgt: %d\n", vocab_type_tgt);

    const auto vocab_type_dft = llama_vocab_type(vocab_dft);
    SPC_DBG("vocab_type dft: %d\n", vocab_type_dft);

    if (vocab_type_tgt != vocab_type_dft) {
        SPC_WRN("draft model vocab type must match target model to use speculation but "
                "vocab_type_dft = %d while vocab_type_tgt = %d\n", vocab_type_dft, vocab_type_tgt);
        return false;
    }

    if (llama_vocab_get_add_bos(vocab_tgt) != llama_vocab_get_add_bos(vocab_dft) ||
        (llama_vocab_get_add_bos(vocab_tgt) && llama_vocab_bos(vocab_tgt) != llama_vocab_bos(vocab_dft))) {
        SPC_WRN("draft model bos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_bos(vocab_tgt), llama_vocab_get_add_bos(vocab_dft),
                llama_vocab_bos(vocab_tgt), llama_vocab_bos(vocab_dft));
        return false;
    }

    if (llama_vocab_get_add_eos(vocab_tgt) != llama_vocab_get_add_eos(vocab_dft) ||
        (llama_vocab_get_add_eos(vocab_tgt) && llama_vocab_eos(vocab_tgt) != llama_vocab_eos(vocab_dft))) {
        SPC_WRN("draft model eos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_eos(vocab_tgt), llama_vocab_get_add_eos(vocab_dft),
                llama_vocab_eos(vocab_tgt), llama_vocab_eos(vocab_dft));
        return false;
    }

    {
        const int n_vocab_tgt = llama_vocab_n_tokens(vocab_tgt);
        const int n_vocab_dft = llama_vocab_n_tokens(vocab_dft);
        const int vocab_diff  = n_vocab_tgt > n_vocab_dft
            ? n_vocab_tgt - n_vocab_dft
            : n_vocab_dft - n_vocab_tgt;

        if (vocab_diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE) {
            SPC_DBG("draft model vocab must closely match target model to use speculation but "
                    "target vocab size %d does not match draft vocab size %d - difference %d, max allowed %d\n",
                    n_vocab_tgt, llama_vocab_n_tokens(vocab_dft), vocab_diff, SPEC_VOCAB_MAX_SIZE_DIFFERENCE);
            return false;
        }

        for (int i = SPEC_VOCAB_CHECK_START_TOKEN_ID; i < std::min(n_vocab_tgt, n_vocab_dft); ++i) {
            const char * token_text_tgt = llama_vocab_get_text(vocab_tgt, i);
            const char * token_text_dft = llama_vocab_get_text(vocab_dft, i);

            if (std::strcmp(token_text_tgt, token_text_dft) != 0) {
                SPC_DBG("draft model vocab must match target model to use speculation but "
                        "token %d content differs - target '%s', draft '%s'\n", i,
                        common_token_to_piece(vocab_tgt, i).c_str(),
                        common_token_to_piece(vocab_dft, i).c_str());
                return false;
            }
        }
    }

    return true;
}

using common_speculative_draft_params_vec = std::vector<common_speculative_draft_params>;

// state of an implementation of speculative decoding
//
// each implementation has a unique type and a state that is implementation-specific
// in a subclass of common_speculative_impl
struct common_speculative_impl {
    const common_speculative_type type;

    uint32_t n_seq;
    int32_t n_max; // maximum draft length after implementation-specific limits

    size_t n_call_begin  = 0; // number of times this implementation was called for refresh.
    size_t n_call_draft  = 0; // number of times this implementation was called for generation.
    size_t n_call_accept = 0; // number of times this implementation was called for accumulation.

    size_t n_gen_drafts = 0; // number of times a draft or part was generated by this implementation.
    size_t n_acc_drafts = 0; // number of times a draft or part was accepted by the target model.
    size_t n_gen_tokens = 0; // number of tokens generated by this implementation.
    size_t n_acc_tokens = 0; // number of tokens accepted by the target model.

    std::vector<size_t> n_acc_tokens_per_pos; // number of tokens accepted per draft position.

    // TODO: track performance of most recent calls
    const bool gen_perf = true; // whether to generate performance stats.

    int64_t t_begin_us  = 0; // total time spent in refresh of this implementation in microseconds.
    int64_t t_draft_us  = 0; // total time spent in generating drafts in this implementation in microseconds.
    int64_t t_accept_us = 0; // total time spent in accumulation of this implementation in microseconds.

    common_speculative_impl(common_speculative_type type, uint32_t n_seq, int32_t n_max) : type(type), n_seq(n_seq), n_max(n_max) {}

    virtual ~common_speculative_impl() = default;

    virtual void begin(llama_seq_id seq_id, const llama_tokens & prompt) = 0;

    virtual bool process(const common_batch & batch) = 0;

    virtual void draft(common_speculative_draft_params_vec & dparams) = 0;

    virtual void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) = 0;

    virtual bool adaptive_dm_supported() const { return false; }
    virtual bool draft_memory_is_shared() const { return false; }

    // (optional) serialize/restore per-seq internal state (e.g. eagle3's deferred boundary).
    virtual bool get_state(llama_seq_id /*seq_id*/, std::vector<uint8_t> & /*data*/) const { return false; }
    virtual bool validate_state(llama_seq_id /*seq_id*/, const std::vector<uint8_t> & data) const {
        return data.empty();
    }
    virtual bool set_state(llama_seq_id /*seq_id*/, const std::vector<uint8_t> & data) {
        return data.empty();
    }

    // (optional) acceptance-adaptive gate counters, read by the server's
    // speculative stats through common_speculative_get_gate_stats().
    virtual common_speculative_gate::gate_stats gate_stats(llama_seq_id /*seq_id*/) const { return {}; }
};

struct common_speculative_impl_draft_simple : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;

    // zero row at the draft input width, stands in for target embeddings the draft cannot read
    std::vector<float> zeros;
    bool zeros_warned = false; // the substitution is reported once

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    common_speculative_impl_draft_simple(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_dft = this->params.ctx_dft;
        auto * ctx_tgt = this->params.ctx_tgt;

        if (!ctx_dft) {
            throw std::runtime_error("draft-simple requires a draft context");
        }

        zeros.assign(llama_model_n_embd_inp(llama_get_model(ctx_dft)), 0.0f);

        SPC_TRC("%s", "adding speculative implementation 'draft-simple'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f\n", this->params.n_max, this->params.n_min, this->params.p_min);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        // TODO: optimize or pass from outside?
        // {
        //     common_params_sampling params;
        //     params.no_perf = false;
        //
        //     params.top_k = 40;
        //     params.top_p = 0.9;
        //
        //     params.samplers = {
        //         COMMON_SAMPLER_TYPE_TOP_K,
        //         COMMON_SAMPLER_TYPE_TOP_P,
        //         COMMON_SAMPLER_TYPE_INFILL,
        //     };
        //
        //     result->smpl = common_sampler_init(llama_get_model(ctx_dft), params);
        // }

        smpls.resize(n_seq);
        for (auto & smpl : smpls) {
            common_params_sampling params;
            params.no_perf = false;
            params.top_k = 10;
            params.samplers.assign(1, COMMON_SAMPLER_TYPE_TOP_K);

            smpl.reset(common_sampler_init(llama_get_model(ctx_dft), params));
        }

        const bool vocab_cmpt = common_speculative_are_compatible(llama_get_model(ctx_tgt), llama_get_model(ctx_dft));
        SPC_DBG("vocab_cmpt = %d\n", vocab_cmpt);

        if (!vocab_cmpt) {
            SPC_ERR("%s", "the target and draft vocabs are not compatible\n");

            throw std::runtime_error("draft model vocab type must match target model to use speculation");
        }

        if (n_seq != llama_n_seq_max(ctx_dft)) {
            SPC_ERR("n_seq mismatch: %d != %d\n", n_seq, llama_n_seq_max(ctx_dft));

            throw std::runtime_error("the draft model number of sequences is incompatible with the speculative n_seq");
        }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());
    }

    bool process(const common_batch & batch_in) override {
        auto * ctx_dft = params.ctx_dft;

        // copy the entries to a batch owned by the draft context, only the last token is output
        batch.clear();
        const int32_t n_tokens = batch_in.size();
        for (int32_t k = 0; k < n_tokens; ++k) {
            const auto & t = batch_in.tokens[k];
            const bool output = k == n_tokens - 1;
            if (t.id != LLAMA_TOKEN_NULL) {
                const int32_t idx = batch.add(t.id, t.pos[0], t.seq_id, output);
                if (t.embd.data) {
                    batch.set_embd(idx, t.embd);
                }
            } else {
                // mtmd input is projected by the target encoder, a draft with a different width cannot read it
                // it gets zeros instead, keeping its positions contiguous
                // ref: https://github.com/ggml-org/llama.cpp/pull/29385#discussion_r4124743243
                const size_t n_embd = t.embd.n_rows * t.embd.n_embd;
                const bool same_width = n_embd == zeros.size();
                if (!same_width && !zeros_warned) {
                    SPC_WRN("target embeddings of size %zu do not fit the draft input width %zu, "
                            "the draft receives zero rows for them and drafts after multimodal input will be poor\n",
                            n_embd, zeros.size());
                    zeros_warned = true;
                }
                const llama_embd embd = same_width ? t.embd : llama_embd{ zeros.data(), 1, zeros.size() };
                batch.add_embd(embd, t.pos.data(), t.seq_id, output);
            }
        }

        if (batch.size() == 0) {
            return true;
        }

        const int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());

        if (ret != 0) {
            SPC_ERR("failed to decode draft batch, ret = %d\n", ret);

            return false;
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            batch.add(dp.id_last, dp.pos0, seq_id, true);
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_batch, true);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                if ((params.n_max <= (int) result.size()) ||
                    (dp.n_max > 0 && dp.n_max <= (int) result.size())) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                batch.add(id, dp.pos0 + i + 1, seq_id, true);
            }

            if (batch.size() == 0) {
                break;
            }

            // evaluate the drafted tokens on the draft model
            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (auto & dp : dparams) {
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};


// EAGLE3 speculative decoding state
//
// Input of draft decoder: (This is different compared to MTP)
//   At "pos P", the decoder takes input pair (t_{P+1}, g_P), with RoPE at P.
//     - t_{P+1} = token at sequence pos P+1 (the *next* token after P)
//     - g_P     = encoder output = projection of target's extracted hidden states at P
//
// Deferred boundary (MTP doesn't have this issue):
//   Within a single process() call with n_tokens, we can only write decoder KV for
//   training pos 0..n_tokens-2. The last training pos (n_tokens-1) needs t_{n_tokens}
//   which lies *outside* this batch — it is the token target will sample next or the first token from next ubatch.
//   So the last training pos of each process() call is *deferred* to whichever next call has
//   the missing token in hand:
//     - multi-ubatch prefill: the next process()'s first token completes the pair
//                              (handled by the per-seq "cross-ubatch bridge")
//     - single-ubatch prefill / after verify: draft()'s seed step uses "dp.id_last"
//                              (target's freshest sample) to complete the pair
//
// Per-seq carry-over state:
//   pending_g_last    [n_embd_dec]  ┐  the deferred boundary's (g, pos). Set by
//   pending_pos_last  llama_pos     ┘  process() at end of ubatch (= last row);
//                                       rebased by accept() to first-non-accepted pos.
//   verify_g          [N × n_embd_dec] snapshot of process()'s encoder output;
//   verify_pos_first  llama_pos         consumed by accept() to recover the right
//   verify_g_rows     int32_t           pending_g_last row for any n_accepted value.
//
// Performance is overall good but there is waste in verify cycle:
//   process() runs encoder + decoder on the *full* verify batch including rows for
//   rejected drafts. The KV at those positions is then dropped.
//
// TODO: Not sure if we need optimization for this waste?
// If so we may need hybrid stash:
//      in verify mode, have process() only stash features and let draft() seed run
//      encoder+decoder on n_accepted+1 rows).
struct common_speculative_impl_draft_eagle3 : public common_speculative_impl {
    common_params_speculative_draft params;
    common_batch batch;     // decoder input, (token, g_embd) pairs
    common_batch batch_enc; // encoder input, built from the extracted target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;       // draft hidden size
    int32_t n_embd_enc = 0;       // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;       // target model hidden size
    int32_t n_layer_tgt = 0;      // target model layer count

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // [per-seq] deferred boundary state
    std::vector<std::vector<float>> pending_g_last;
    std::vector<llama_pos>          pending_pos_last;

    // [per-seq] snapshot of the most recent process()'s encoder output
    std::vector<std::vector<float>> verify_g;         // [n_seq][n_rows * n_embd_dec]
    std::vector<llama_pos>          verify_pos_first; // [n_seq] — pos of verify_g[seq][0]
    std::vector<int32_t>            verify_g_rows;    // [n_seq] — number of rows

    // scratch buffer for concatenated target features [n_tokens, n_embd_enc]
    std::vector<float> features_buf;
    std::vector<float> g_embd_buf;

    common_speculative_impl_draft_eagle3(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        SPC_TRC("%s", "adding speculative implementation 'draft-eagle3'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f, backend_sampling=%d\n", params.draft.n_max, params.draft.n_min, params.draft.p_min, (int) params.draft.backend_sampling);

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "EAGLE3 requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        if (target_layer_ids_n != 3) {
            throw std::runtime_error("draft model is not eagle3 (expected 3 extract layers, got " +
                                     std::to_string(target_layer_ids_n) + ")");
        }

        n_embd_tgt = llama_model_n_embd(model_tgt);
        n_embd_dec = llama_model_n_embd(model_dft);
        n_embd_enc = (int32_t) target_layer_ids_n * n_embd_tgt;
        n_layer_tgt = llama_model_n_layer(model_tgt);

        batch     = common_batch(ctx_dft);
        batch_enc = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' hidden states
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            if (target_layer_ids[k] < n_layer_tgt) {
                llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
            } else if (target_layer_ids[k] == n_layer_tgt) {
                llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
            } else {
                GGML_ABORT("EAGLE3: target layer id %d exceeds target n_layer %d", target_layer_ids[k], n_layer_tgt);
            }
        }

        // turn on extraction of the draft model's pre-norm hidden state
        // (used both for the encoder output g_embd and the decoder pre-norm output).
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        pending_g_last.assign(n_seq, std::vector<float>(n_embd_dec, 0.0f));
        pending_pos_last.assign(n_seq, -1);

        verify_g.assign(n_seq, std::vector<float>());
        verify_pos_first.assign(n_seq, -1);
        verify_g_rows.assign(n_seq, 0);
    }

    ~common_speculative_impl_draft_eagle3() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }
        // expected state after prefill: ctx_dft has pos 0..N-2 (last position is deferred to
        // draft()'s seed step). Warn only if more than one position is missing.
        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max_any(llama_get_memory(ctx_dft), seq_id);
        if (pos_max < N - 2) {
            SPC_WRN("ctx_dft pos_max=%d < N-2=%d — process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 2);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() || batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // i_batch_beg[seq] / i_batch_end[seq]: inclusive batch indices of this seq's
        // first/last token in batch_in. Assumes per-seq tokens are contiguous within
        // the ubatch (server's default ordering).
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        // Interleave each extract_layer's hidden state into a contiguous buffer of
        // shape [n_tokens, target_layer_ids_n * n_embd_tgt]. Then run EAGLE3 encoder
        // to get one g_embd row per token.
        features_buf.resize((size_t) n_tokens * n_embd_enc, 0.0f);

        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            const float * layer = target_layer_ids[k] < n_layer_tgt
                ? llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k])
                : llama_get_embeddings_nextn(ctx_tgt);
            if (!layer) {
                GGML_ABORT("EAGLE3: target layer %d input not extracted.", target_layer_ids[k]);
            }
            for (int32_t i = 0; i < n_tokens; ++i) {
                float * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                const float * src = layer + (size_t) i * n_embd_tgt;
                std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
            }
        }

        g_embd_buf.resize((size_t) n_tokens * n_embd_dec);

        // llama_process() requires the full encoder batch to fit in n_ubatch.
        // Allow batch > ubatch: eagle3's per-token encoder can be chunked safely.
        const int32_t n_ubatch_dft = (int32_t) llama_n_ubatch(ctx_dft);
        for (int32_t i = 0; i < n_tokens; i += n_ubatch_dft) {
            const int32_t n_chunk = std::min(n_ubatch_dft, n_tokens - i);

            // the per-token encoder does not use positions, generate placeholder ones from the memory state
            batch_enc.clear();
            llama_pos pos = llama_memory_seq_pos_max_any(llama_get_memory(ctx_dft), 0) + 1;
            for (int32_t j = 0; j < n_chunk; ++j) {
                batch_enc.add_embd({ features_buf.data() + (size_t) (i + j) * n_embd_enc, 1, (size_t) n_embd_enc }, &pos, 0, true);
                pos++;
            }

            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_ENCODE, batch_enc.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                        rc, (int) n_chunk, (int) i);
                return false;
            }

            // g_embd has shape [n_chunk, n_embd_dec] in ctx_dft's pre-norm embeddings buffer.
            const float * g_embd_chunk = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(g_embd_chunk && "EAGLE3 encoder produced no output.");
            std::memcpy(g_embd_buf.data() + (size_t) i * n_embd_dec,
                        g_embd_chunk,
                        (size_t) n_chunk * n_embd_dec * sizeof(float));
        }

        const float * g_embd = g_embd_buf.data();

        const size_t row_bytes = (size_t) n_embd_dec * sizeof(float);

        // EAGLE3 decoder input convention: at memory pos P the input pair is
        // (token[P+1], g_embd[P]). This shifts the token index "left by one" relative to g_embd.
        //
        // Per seq, in order:
        //   (a) cross-ubatch bridge — when applicable, write the previously-deferred
        //       pos using this ubatch's first token + pending_g_last.
        //   (b) main write loop — for k in [beg, end-1], write (token[k+1], g_embd[k])
        //       at pos[k]. The last training pos (k=end) is left unwritten = new
        //       deferred boundary, completed by the next process() or draft() call.
        //   (c) refresh deferred state — stash this ubatch's full g_embd into verify_g,
        //       update pending_g_last / pending_pos_last to the last row.
        batch.clear();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const int32_t beg = i_batch_beg[seq_id];
            const int32_t end = i_batch_end[seq_id];
            if (beg < 0 || end < 0) {
                continue;
            }

            // cross-ubatch bridge — complete the prior ubatch's deferred boundary.
            // Fires iff all three preconditions hold:
            //   1) pending_pos_last >= 0
            //   2) pending_pos_last + 1 == pos[beg]
            //   3) pending_pos_last > dft_pos_max // TODO: is this check needed?
            const llama_pos pending_pos = pending_pos_last[seq_id];
            if (pending_pos >= 0 && pending_pos + 1 == batch_in.tokens[beg].pos[0]) {
                const llama_pos dft_pos_max = llama_memory_seq_pos_max_any(llama_get_memory(ctx_dft), seq_id);
                if (pending_pos > dft_pos_max) {
                    const int32_t idx = batch.add(batch_in.tokens[beg].id, pending_pos, seq_id, /*output=*/ false);
                    batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
                }
            }

            for (int32_t k = beg; k < end; ++k) {
                const int32_t idx = batch.add(batch_in.tokens[k + 1].id, batch_in.tokens[k].pos[0], seq_id, /*output=*/ false);
                batch.set_embd(idx, { g_embd + (size_t) k * n_embd_dec, 1, (size_t) n_embd_dec });
            }

            // refresh deferred state
            const int32_t n_rows = end - beg + 1;
            verify_pos_first[seq_id] = batch_in.tokens[beg].pos[0];
            pending_pos_last[seq_id] = batch_in.tokens[end].pos[0];
            verify_g_rows[seq_id]    = n_rows;
            verify_g[seq_id].resize((size_t) n_rows * n_embd_dec, 0.0f);
            std::memcpy(verify_g[seq_id].data(),       g_embd + (size_t) beg * n_embd_dec, row_bytes * n_rows);
            std::memcpy(pending_g_last[seq_id].data(), g_embd + (size_t) end * n_embd_dec, row_bytes);
        }

        if (batch.size() > 0) {
            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, ubatch_pos[0]=%d)\n",
                        rc, (int) batch.size(), (int) batch_in.tokens[0].pos[0]);
                return false;
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        // Complete the deferred boundary pair (dp.id_last, pending_g_last) at memory
        // pos pending_pos_last. dp.id_last is target's freshest sample (= corrected
        // token after verify, or first generated token after prefill), matching the
        // EAGLE3 input convention (token[P+1], g_embd[P]) at pos P.
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }
            if (pending_pos_last[seq_id] < 0) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, pending_pos_last[seq_id], -1);

            const int32_t idx = batch.add(dp.id_last, pending_pos_last[seq_id], seq_id, true);
            batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
        }

        if (batch.size() == 0) {
            return;
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_batch, true);
                // pre-norm hidden state of this position becomes g_embd for the next step
                const float * prenorm = llama_get_embeddings_nextn_ith(ctx_dft, i_batch);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                // (configurable via --spec-draft-p-min, set to 0.0 to disable early-stop)
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (params.n_max <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                const int32_t idx = batch.add(id, pending_pos_last[seq_id] + (i + 1), seq_id, true);
                batch.set_embd(idx, { prenorm, 1, (size_t) n_embd_dec });
            }

            if (batch.size() == 0) {
                break;
            }

            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_g_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_g = std::min<int32_t>(n_accepted, n_rows - 1);
        pending_pos_last[seq_id] = verify_pos_first[seq_id] + i_g;
        std::memcpy(pending_g_last[seq_id].data(),
                    verify_g[seq_id].data() + (size_t) i_g * n_embd_dec,
                    (size_t) n_embd_dec * sizeof(float));
    }

    // we only need to stash the deferred boundary's g_embd row for recurrent/hybrid targets:
    // their single-position checkpoints drop it on restore
    bool need_boundary_stash() const {
        const llama_model * model_tgt = llama_get_model(params.ctx_tgt);
        return llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (!need_boundary_stash()) {
            return false;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq || pending_pos_last[seq_id] < 0) {
            return false;
        }

        const llama_pos          pos = pending_pos_last[seq_id];
        const std::vector<float> & g = pending_g_last[seq_id];

        data.resize(sizeof(llama_pos) + g.size() * sizeof(float));
        std::memcpy(data.data(),                     &pos,     sizeof(llama_pos));
        std::memcpy(data.data() + sizeof(llama_pos), g.data(), g.size() * sizeof(float));
        return true;
    }

    bool validate_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) const override {
        if (!need_boundary_stash()) {
            return data.empty();
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return false;
        }
        if (data.empty()) {
            return true;
        }
        if (data.size() != sizeof(llama_pos) + (size_t) n_embd_dec * sizeof(float)) {
            return false;
        }

        llama_pos pos = -1;
        std::memcpy(&pos, data.data(), sizeof(llama_pos));
        return pos >= 0;
    }

    bool set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (!validate_state(seq_id, data)) {
            return false;
        }
        if (!need_boundary_stash()) {
            return true;
        }
        if (data.empty()) {
            pending_pos_last[seq_id] = -1;
            std::fill(pending_g_last[seq_id].begin(), pending_g_last[seq_id].end(), 0.0f);
            return true;
        }

        llama_pos pos = -1;
        std::memcpy(&pos, data.data(), sizeof(llama_pos));

        pending_pos_last[seq_id] = pos;
        GGML_ASSERT(pending_g_last[seq_id].size() == (size_t) n_embd_dec);
        std::memcpy(pending_g_last[seq_id].data(), data.data() + sizeof(llama_pos), (size_t) n_embd_dec * sizeof(float));
        return true;
    }
};

// DFlash: block-diffusion drafting with a draft-side KV cache injection
struct common_speculative_impl_draft_dflash : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;        // noise tokens
    common_batch batch_inject; // target features for KV cache injection

    std::vector<float> features_buf; // [n_chunk, n_embd_enc] gathered target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;  // draft hidden size
    int32_t n_embd_enc = 0;  // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;  // target model hidden size

    int32_t     block_size    = 0;
    llama_token mask_token_id = 0;

    // block-internal attention
    bool causal_attn = false;

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // inject target features from the target's device buffer instead of host copies (env LLAMA_DFLASH_DEV=0 disables)
    bool use_dev_features = false;
    bool sparse_output = false;

    // when positive, use SWA Bounded Replay
    // ref: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf
    int32_t swa_bound = 0;

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)
    {
        // DFlash input is [id_last, <mask> * (block_size-1)]: in-place denoising yields at most block_size-1 draft tokens
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ true,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ true,
        });
    }

protected:
    // what init() sets up, per draft type
    struct dflash_options {
        int32_t n_draft_max;      // longest draft a block yields, n_max and n_min are clamped to it
        bool    backend_sampling; // the block logits can be sampled on the backend
        bool    dev_features;     // the target features can come from the target's device buffer
        bool    nextn_masked;     // h_nextn is only read at the output rows
    };

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq,
            common_speculative_type type)
        : common_speculative_impl(type, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "DFlash requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        sparse_output = llama_dflash_supports_sparse_output(model_dft);
        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        GGML_ASSERT(target_layer_ids_n > 0 && "DFlash model has no target_layer_ids");

        n_embd_tgt    = llama_model_n_embd(model_tgt);
        n_embd_dec    = llama_model_n_embd(model_dft);
        n_embd_enc    = (int32_t) target_layer_ids_n * n_embd_tgt;

        // read the trained block size from the dflash.block_size metadata key
        block_size = 16;
        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.block_size", buf, sizeof(buf)) >= 0) {
                block_size = std::atoi(buf);
            }
            if (llama_model_meta_val_str(model_dft, "dflash.attention.causal", buf, sizeof(buf)) >= 0) {
                causal_attn = std::strcmp(buf, "true") == 0;
            }
        }
        causal_attn = common_speculative_dflash_causal_attn(model_dft);

        mask_token_id = llama_vocab_mask(llama_model_get_vocab(model_dft));

        LOG_INF("%s: adding speculative implementation '%s'\n", __func__, common_speculative_type_to_str(type).c_str());
        if (type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 || type == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR) {
            LOG_INF("%s: %s uses its fixed trained block; Bee adaptive draft-max is disabled\n",
                    __func__, type == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR ? "LiliCorr" : "DFlash2");
        }
        LOG_INF("%s: - n_max=%d, n_min=%d, p_min=%.2f\n", __func__, this->params.n_max, this->params.n_min, this->params.p_min);
        LOG_INF("%s: - block_size=%d, mask_token_id=%d, n_extract=%u\n", __func__,
                block_size, mask_token_id, target_layer_ids_n);
    }

    void init(const dflash_options & opt) {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const llama_model * model_dft = llama_get_model(ctx_dft);

        const int32_t n_swa_dft = llama_model_n_swa(model_dft);

        {
            const bool is_swa_bounded = n_swa_dft > 1 && llama_model_meta_val_str(model_dft, "dflash.hyper_connection.count", nullptr, 0) >= 0;
            if (is_swa_bounded) {
                GGML_ASSERT(llama_model_n_layer(model_dft) == llama_model_n_layer_swa(model_dft));
                swa_bound = n_swa_dft - 1 + (int32_t) llama_n_rs_seq(ctx_tgt);
            }
        }

        const int32_t n_draft_max = opt.n_draft_max;
        if (this->params.n_max > n_draft_max || this->params.n_min > n_draft_max) {
            LOG_WRN("%s: requested draft size (n_max=%d, n_min=%d) exceeds the trained block size %d -- clamping to %d\n",
                    __func__, this->params.n_max, this->params.n_min, block_size, n_draft_max);
            this->params.n_max = std::min(this->params.n_max, n_draft_max);
            this->params.n_min = std::min(this->params.n_min, n_draft_max);
        }
        this->n_max = this->params.n_max;

        batch        = common_batch(ctx_dft);
        batch_inject = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(model_dft, sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        int32_t target_device_count = 0;
        const llama_model * model_tgt = llama_get_model(ctx_tgt);
        for (int32_t i = 0; i < llama_model_n_devices(model_tgt); ++i) {
            ggml_backend_dev_t dev = llama_model_get_device(model_tgt, i);
            target_device_count += ggml_backend_dev_is_meta(dev)
                ? (int32_t) ggml_backend_meta_device_count(dev)
                : 1;
        }
        const bool use_backend_sampling = opt.backend_sampling && common_speculative_dflash_backend_sampling_allowed(
                this->params.backend_sampling, target_device_count, type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2);
        if (this->params.backend_sampling && !use_backend_sampling && opt.backend_sampling) {
            SPC_WRN("%s\n", "target output is split across devices; using CPU draft sampler");
        }
        if (use_backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' input embeddings
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
        }

        // the device buffer keeps layers in ascending id order, the fc input expects target_layer_ids order
        {
            const char * env = getenv("LLAMA_DFLASH_DEV");
            const bool ascending = std::adjacent_find(target_layer_ids, target_layer_ids + target_layer_ids_n,
                    [](int32_t a, int32_t b) { return a >= b; }) == target_layer_ids + target_layer_ids_n;

            use_dev_features = opt.dev_features && ascending && (env == nullptr || atoi(env) != 0);
            if (use_dev_features) {
                llama_set_embeddings_layer_inp_dev(ctx_tgt, true);
                use_dev_features = llama_supports_embd_row(ctx_dft);
                if (!use_dev_features) {
                    llama_set_embeddings_layer_inp_dev(ctx_tgt, false);
                }
            }
            LOG_INF("%s: DFlash target features via %s\n", __func__, use_dev_features ? "device buffer" : "host copies");
        }

        llama_set_embeddings_nextn(ctx_dft, true, opt.nextn_masked);
        llama_set_causal_attn(ctx_dft, causal_attn); // DFlash needs non-causal attention unless the model says otherwise
    }

    // LiliCorr and the Inkling2 DSpark keep context features from h_nextn; the other heads only need the KV cache
    // called after the injection of a chunk, while h_nextn still holds the context features of batch_inject
    virtual void store_context_features(llama_seq_id /*seq_id*/, int32_t /*n_chunk*/) {}

public:
    ~common_speculative_impl_draft_dflash() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        const llama_pos pos_max = llama_memory_seq_pos_max_any(llama_get_memory(params.ctx_dft), seq_id);
        if (pos_max < N - 1) {
            LOG_WRN("%s: ctx_dft pos_max=%d < N-1=%d - process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    __func__, (int) pos_max, N - 1);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        // Target prefill may contain token IDs or multimodal embeddings. Both
        // produce the target-layer features used to seed the draft KV cache, so
        // embeddings are injected too, except the pinned ones skipped below.
        // TODO: revisit after https://github.com/ggml-org/llama.cpp/pull/24669 is merged
        const bool has_tokens     = batch_in.has_token();
        const bool has_embeddings = batch_in.has_embd();
        if (has_tokens == has_embeddings) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // per-seq inclusive batch range (assumes each seq's tokens are contiguous in the batch)
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int32_t k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const int32_t n_ubatch = (int32_t) llama_n_ubatch(ctx_dft);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] < 0) {
                continue;
            }
            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;

            // an M-RoPE image pins all its rows to one position, so a windowed draft
            // cache cannot free cells for it - skip it, the draft can jump over the gap
            const bool pos_pinned = batch_in.tokens[i_batch_beg[seq_id]].pos[0] == batch_in.tokens[i_batch_end[seq_id]].pos[0];
            if (has_embeddings && n_rows > 1 && pos_pinned) {
                continue;
            }

            int32_t start_offset = 0;
            if (swa_bound > 0) {
                const llama_pos pos_max = batch_in.tokens[i_batch_end[seq_id]].pos[0];
                start_offset = n_rows;
                while (start_offset > 0 &&
                        (int64_t) pos_max - (int64_t) batch_in.tokens[i_batch_beg[seq_id] + start_offset - 1].pos[0] < swa_bound) {
                    --start_offset;
                }
                if (start_offset > 0) {
                    const llama_pos p_first = batch_in.tokens[i_batch_beg[seq_id] + start_offset].pos[0];
                    const llama_pos p_last  = llama_memory_seq_pos_max_any(llama_get_memory(ctx_dft), seq_id);
                    if (p_last >= 0 && p_first != p_last + 1) {
                        llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
                    }
                }
            }
            for (int32_t offset = start_offset; offset < n_rows; offset += n_ubatch) {
                const int32_t n_chunk = std::min(n_ubatch, n_rows - offset);

                if (use_dev_features) {
                    // the features are the target batch rows in the target's device buffer
                    batch_inject.clear();
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        const int32_t   row        = i_batch_beg[seq_id] + offset + i;
                        const llama_pos p          = batch_in.tokens[row].pos[0];
                        const llama_pos pos_arr[4] = { p, p, p, 0 };
                        batch_inject.add_embd_row(row, pos_arr, seq_id, false);
                    }

                    const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                    if (rc != 0) {
                        LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                                __func__, rc, (int) n_chunk, (int) offset);
                        return false;
                    }
                    store_context_features(seq_id, n_chunk);
                    continue;
                }

                // gather target features per extract layer; the fused decode encodes and
                // injects them into the K/V cache at the target positions
                features_buf.resize((size_t) n_chunk * n_embd_enc);
                for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                    const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
                    if (!layer) {
                        GGML_ABORT("DFlash: target layer %d input not extracted.", target_layer_ids[k]);
                    }
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        float       * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                        const float * src = layer + (size_t) (i_batch_beg[seq_id] + offset + i) * n_embd_tgt;
                        std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
                    }
                }

                batch_inject.clear();
                for (int32_t i = 0; i < n_chunk; ++i) {
                    const llama_pos p = batch_in.tokens[i_batch_beg[seq_id] + offset + i].pos[0];
                    const llama_pos pos_arr[4] = { p, p, p, 0 };
                    batch_inject.add_embd({ features_buf.data() + (size_t) i * n_embd_enc, 1, (size_t) n_embd_enc }, pos_arr, seq_id, false);
                }
                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                if (rc != 0) {
                    LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                            __func__, rc, (int) n_chunk, (int) offset);
                    return false;
                }
                store_context_features(seq_id, n_chunk);
            }
        }

        return true;
    }

    bool can_defer_features() const {
        return use_dev_features && type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH && n_seq == 1;
    }

    bool inject_rows(llama_seq_id seq_id, int32_t first_row, llama_pos first_pos, int32_t count) {
        if (count <= 0 || count > (int32_t) llama_n_ubatch(params.ctx_dft)) {
            return false;
        }
        batch_inject.clear();
        for (int32_t i = 0; i < count; ++i) {
            const llama_pos p = first_pos + i;
            const llama_pos pos_arr[4] = { p, p, p, 0 };
            batch_inject.add_embd_row(first_row + i, pos_arr, seq_id, false);
        }
        return llama_process(params.ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get()) == 0;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = dp.dflash1_n_max > 0
                ? std::min(params.n_max, std::max(dp.dflash1_n_max, params.n_min))
                : params.n_max;
            const int32_t n_block_tokens = n_draft + 1;
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                // Only the mask positions are sampled.
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, i > 0 || !sparse_output || dp.dflash1_n_max < 0);
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            // greedily read the predicted block at this sequence's noise positions 1..n_block_tokens-1
            for (int32_t i = 1; i < n_block_tokens; ++i) {
                common_sampler_sample(smpl, ctx_dft, beg + i, true);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i - 1, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                if (cur_p->data[0].p < params.p_min) {
                    break;
                }

                common_sampler_accept(smpl, id, true);

                result.push_back(id);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }

    bool adaptive_dm_supported() const override {
        return type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH || type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;
    }

};

// DSpark: a semi-autoregressive Markov head (+ Confidence head) on the block, anchor-first block layout
struct common_speculative_impl_draft_dspark final : public common_speculative_impl_draft_dflash {
    // bonus anchor (SpecForge exports) when false: slot 0 is a bonus token, not a prediction slot
    bool sample_from_anchor = true;

    // the Markov head reads the context state of the last committed token (Inkling2 f_rnn)
    // it comes back from the injection as h_nextn, kept for the last ctx_rows positions of each sequence
    bool has_markov_context = false;
    size_t ctx_rows = 0;
    std::vector<float>     ctx_embd;
    std::vector<llama_pos> ctx_pos;

    // per-token state of the block tokens, n_embd_dec wide: the context state on the anchor row, [uniform | 1/temp] on the draft rows, see llama_batch_ext_select_n_embd_state
    // with probabilistic drafting the graph draws each block token from it and returns [token, k, ids, probs] in h_nextn
    std::vector<float>        block_state;
    std::vector<std::mt19937> draw_rng;
    std::vector<int64_t>      draw_seed; // the seed each generator was last seeded with (-1: reseed)

    common_speculative_impl_draft_dspark(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK)
    {
        const llama_model * model_dft = llama_get_model(this->params.ctx_dft);

        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.sample_from_anchor", buf, sizeof(buf)) >= 0) {
                sample_from_anchor = std::strcmp(buf, "true") == 0;
            }
            if (llama_model_meta_val_str(model_dft, "dflash.has_markov_context", buf, sizeof(buf)) >= 0) {
                has_markov_context = std::strcmp(buf, "true") == 0;
            }
        }

        if (has_markov_context) {
            ctx_rows = (size_t) block_size + 1;
            ctx_embd.resize((size_t) n_seq * ctx_rows * (size_t) n_embd_dec);
            ctx_pos.assign((size_t) n_seq * ctx_rows, -1);
            block_state.reserve((size_t) n_seq * block_size * n_embd_dec);
            draw_rng.resize(n_seq);
            draw_seed.assign(n_seq, -1);
        }

        if (this->params.p_min > 0.0f) {
            char buf[16] = {};
            const bool has_conf =
                llama_model_meta_val_str(model_dft, "dflash.has_confidence_head", buf, sizeof(buf)) < 0 ||
                std::strcmp(buf, "true") == 0;
            if (!has_conf) {
                throw std::runtime_error("DSpark draft has no confidence head: please set --spec-draft-p-min 0");
            }
        }

        LOG_INF("%s: - sample_from_anchor=%s, has_markov_context=%s\n", __func__,
                sample_from_anchor ? "true" : "false", has_markov_context ? "true" : "false");

        // anchor-first DSpark yields a full block_size draft tokens
        // the context state is read back from h_nextn at every injected row
        init({
            /* .n_draft_max      = */ sample_from_anchor ? block_size : block_size - 1,
            /* .backend_sampling = */ true,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ !has_markov_context,
        });
    }

protected:
    void store_context_features(llama_seq_id seq_id, int32_t n_chunk) override {
        if (!has_markov_context) {
            return;
        }
        const float * state = llama_get_embeddings_nextn(params.ctx_dft);
        if (!state) {
            return;
        }
        const llama_pos pos_min = std::max(0, batch_inject.tokens.back().pos[0] - block_size);
        for (int32_t i = 0; i < n_chunk; ++i) {
            const llama_pos pos = batch_inject.tokens[i].pos[0];
            if (pos < pos_min) {
                continue;
            }
            const size_t slot = (size_t) seq_id * ctx_rows + (size_t) pos % ctx_rows;
            std::memcpy(ctx_embd.data() + slot * (size_t) n_embd_dec, state + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
            ctx_pos[slot] = pos;
        }
    }

    // context state of the token before the block, nullptr if it was not injected
    const float * get_context_state(llama_seq_id seq_id, llama_pos pos) const {
        if (pos < 0) {
            return nullptr;
        }
        const size_t slot = (size_t) seq_id * ctx_rows + (size_t) pos % ctx_rows;
        return ctx_pos[slot] == pos ? ctx_embd.data() + slot * (size_t) n_embd_dec : nullptr;
    }

public:
    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // the markov context draws: reseed per request rather than per round, or two identical requests differ
        if (has_markov_context && seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            draw_seed[seq_id] = -1;
        }

        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);
        std::vector<bool>    sampled    (n_seq,  false);

        block_state.clear();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            // the Markov head reads the context state of the token before the block, no draft without it
            const float * state = has_markov_context ? get_context_state(seq_id, dp.pos0 - 1) : nullptr;
            if (has_markov_context && !state) {
                continue;
            }

            // the graph draws the block at the target's temperature, the verifier then does rejection sampling with q
            sampled[seq_id] = has_markov_context && params.probabilistic && dp.result_q && dp.temp > 0.0f;
            if (sampled[seq_id] && draw_seed[seq_id] != dp.seed) {
                draw_seed[seq_id] = dp.seed;
                // the default seed means random; mixed so it differs from the target's, as in spec_retune
                draw_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = params.n_max;
            const int32_t n_block_tokens = n_draft + (sample_from_anchor ? 0 : 1);

            // all blocks share one decode: a block that does not fit in the draft context fails every sequence's draft
            if ((uint64_t) dp.pos0 + n_block_tokens > llama_n_ctx_seq(ctx_dft)) {
                continue;
            }

            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                const int32_t idx = batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, true);
                if (state) {
                    // reserved up front, so the views of the earlier tokens stay valid
                    GGML_ASSERT(block_state.size() + n_embd_dec <= block_state.capacity());
                    float * row = block_state.data() + block_state.size();
                    if (i == 0) {
                        block_state.insert(block_state.end(), state, state + n_embd_dec);
                    } else {
                        block_state.resize(block_state.size() + n_embd_dec, 0.0f);
                        if (sampled[seq_id]) {
                            // u in [0, 1): a draw in double can round up to 1 in float
                            const float u = (float) std::uniform_real_distribution<double>(0.0, 1.0)(draw_rng[seq_id]);
                            row[0] = std::min(u, std::nextafter(1.0f, 0.0f));
                            row[1] = 1.0f / dp.temp;
                        }
                    }
                    batch.set_embd_state(idx, { row, 1, (size_t) n_embd_dec });
                }
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            // bonus-anchor drafts read the mask positions only, like DFlash
            const int32_t i_draft_beg = sample_from_anchor ? 0 : 1;

            if (sampled[seq_id]) {
                // the tokens the graph drew, and the distribution q each one was drawn from
                const float * draws = llama_get_embeddings_nextn(ctx_dft);
                GGML_ASSERT(draws && "DSpark draws missing from h_nextn");
                for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                    const float * row = draws + (size_t) (beg + i) * n_embd_dec;
                    const int32_t n_cand = (int32_t) row[1];

                    auto & q = dp.result_q->emplace_back();
                    q.reserve(n_cand);
                    for (int32_t k = 0; k < n_cand; ++k) {
                        const float p = row[2 + n_cand + k];
                        q.push_back({ (llama_token) row[2 + k], std::log(p), p });
                    }
                    result.push_back((llama_token) row[0]);
                }
                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                    dp.result_q->clear();
                }
                continue;
            }

            // DSpark: read from the first draft slot, truncate below the confidence threshold
            const float * conf = params.p_min > 0.0f ? llama_get_embeddings_nextn(ctx_dft) : nullptr;
            for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                const int32_t idx = beg + i;

                if (conf && conf[(size_t) idx * n_embd_dec] < params.p_min) {
                    break;
                }

                common_sampler_sample(smpl, ctx_dft, idx, true);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                common_sampler_accept(smpl, id, true);

                result.push_back(id);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }
    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (!has_markov_context || seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return false;
        }
        const uint32_t header[] = { 0x4b505344, 1, uint32_t(n_embd_dec), uint32_t(ctx_rows) }; // DSPK v1
        const size_t rows_offset = size_t(seq_id)*ctx_rows;
        const size_t positions_size = ctx_rows*sizeof(llama_pos);
        const size_t embeddings_size = ctx_rows*size_t(n_embd_dec)*sizeof(float);
        data.resize(sizeof(header) + positions_size + embeddings_size);
        std::memcpy(data.data(), header, sizeof(header));
        std::memcpy(data.data() + sizeof(header), ctx_pos.data() + rows_offset, positions_size);
        std::memcpy(data.data() + sizeof(header) + positions_size,
                ctx_embd.data() + rows_offset*size_t(n_embd_dec), embeddings_size);
        return true;
    }

    bool validate_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) const override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return false;
        }
        if (data.empty()) {
            return true;
        }
        if (!has_markov_context) {
            return false;
        }
        const uint32_t header[] = { 0x4b505344, 1, uint32_t(n_embd_dec), uint32_t(ctx_rows) };
        const size_t expected_size = sizeof(header) + ctx_rows*sizeof(llama_pos) +
                ctx_rows*size_t(n_embd_dec)*sizeof(float);
        if (data.size() != expected_size || std::memcmp(data.data(), header, sizeof(header)) != 0) {
            return false;
        }
        for (size_t i = 0; i < ctx_rows; ++i) {
            llama_pos pos;
            std::memcpy(&pos, data.data() + sizeof(header) + i*sizeof(pos), sizeof(pos));
            if (pos < -1 || (pos >= 0 && size_t(pos)%ctx_rows != i)) {
                return false;
            }
        }
        return true;
    }

    bool set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (!validate_state(seq_id, data)) {
            return false;
        }
        if (!has_markov_context) {
            return true;
        }
        const size_t rows_offset = size_t(seq_id)*ctx_rows;
        auto * positions = ctx_pos.data() + rows_offset;
        auto * embeddings = ctx_embd.data() + rows_offset*size_t(n_embd_dec);
        if (data.empty()) {
            std::fill_n(positions, ctx_rows, -1);
            std::fill_n(embeddings, ctx_rows*size_t(n_embd_dec), 0.0f);
        } else {
            constexpr size_t header_size = 4*sizeof(uint32_t);
            const size_t positions_size = ctx_rows*sizeof(llama_pos);
            std::memcpy(positions, data.data() + header_size, positions_size);
            std::memcpy(embeddings, data.data() + header_size + positions_size,
                    ctx_rows*size_t(n_embd_dec)*sizeof(float));
        }
        return true;
    }
};

// DFlash2: walks the lattice of the selector over the top-k candidates of the block
struct common_speculative_impl_draft_dflash2 final : public common_speculative_impl_draft_dflash {
    int32_t selector_top_k = 0;

    // probabilistic drafting: one generator per sequence and the seed it was last seeded with (-1: reseed)
    std::vector<std::mt19937> dflash2_rng;
    std::vector<int64_t>      dflash2_seed;

    common_speculative_impl_draft_dflash2(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2)
    {
        selector_top_k = llama_model_dflash_selector_top_k(llama_get_model(this->params.ctx_dft));
        dflash2_rng.resize(n_seq);
        dflash2_seed.assign(n_seq, -1);

        // DFlash2 reads its selector lattice from h_nextn and never consumes raw logits
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ false,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ false,
        });
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            // reseed per request rather than per round, or two identical requests differ
            dflash2_seed[seq_id] = -1;
        }

        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = params.n_max;
            const int32_t n_block_tokens = n_draft + 1;
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto & result = *dp.result;

            const float * lattice = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(lattice && "DFlash2 selector produced no lattice");

            // DFlash2 can instead sample each step and hand q to the verifier for rejection sampling
            const bool sample = params.probabilistic && dp.result_q;

            // greedy keeps temperature 1, sampling uses the target's
            const float temp = sample ? dp.temp : 1.0f;

            if (sample && dflash2_seed[seq_id] != dp.seed) {
                dflash2_seed[seq_id] = dp.seed;
                // the default seed means random; mixed so it differs from the target's, as in spec_retune
                dflash2_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
            }

            std::vector<float>   probs;
            std::vector<int32_t> sorted_idx;

            int32_t predecessor = 0;
            for (int32_t i = 1; i < n_block_tokens; ++i) {
                const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                const int32_t top_k = selector_top_k;
                const float * scores = row + top_k + (size_t) predecessor * top_k;

                predecessor = (int32_t) std::distance(scores,
                        std::max_element(scores, scores + top_k));
                if (params.p_min > 0.0f || sample) {
                    // softmax(scores / temp) at the argmax, i.e. 1 / sum(exp((s_k - s_max) / temp))
                    probs.resize(top_k);
                    float sum = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) {
                        probs[k] = std::exp((scores[k] - scores[predecessor]) / temp);
                        sum += probs[k];
                    }
                    if (1.0f / sum < params.p_min) {
                        break;
                    }
                    for (int32_t k = 0; k < top_k; ++k) {
                        probs[k] /= sum;
                    }
                }
                if (sample) {
                    // ggml_top_k leaves candidates unordered, so walk them by token id to keep a seed's draft stable
                    sorted_idx.resize(top_k);
                    for (int32_t k = 0; k < top_k; ++k) {
                        sorted_idx[k] = k;
                    }
                    std::sort(sorted_idx.begin(), sorted_idx.end(), [row](int32_t a, int32_t b) { return row[a] < row[b]; });

                    // a round-off overshoot keeps the argmax, which has q > 0
                    double u = std::uniform_real_distribution<double>(0.0, 1.0)(dflash2_rng[seq_id]);
                    for (const int32_t k : sorted_idx) {
                        u -= probs[k];
                        if (u < 0.0) {
                            predecessor = k;
                            break;
                        }
                    }

                    auto & q = dp.result_q->emplace_back();
                    q.reserve(top_k);
                    for (int32_t k = 0; k < top_k; ++k) {
                        q.push_back({ (llama_token) row[k], scores[k], probs[k] });
                    }
                }
                result.push_back((llama_token) row[predecessor]);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
                if (sample) {
                    dp.result_q->clear();
                }
            }
        }
    }
};

// LiliCorr: walks the lattice of the scorer over the top-k candidates of the block, which reads the
// context features of the anchor; they come back from the injection and are kept per sequence
struct common_speculative_impl_draft_lilicorr final : public common_speculative_impl_draft_dflash {
    int32_t lilicorr_top_k = 0;

    // context features of the last lilicorr_rows positions of each sequence, indexed by position
    size_t lilicorr_rows = 0;
    std::vector<float> lilicorr_embd;
    std::vector<llama_pos> lilicorr_pos;

    common_speculative_impl_draft_lilicorr(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR)
    {
        char lilicorr_meta[32] = {};
        lilicorr_top_k = llama_model_meta_val_str(llama_get_model(this->params.ctx_dft), "lilicorr.candidate_topk", lilicorr_meta, sizeof(lilicorr_meta)) >= 0
                ? std::atoi(lilicorr_meta) : 0;
        lilicorr_rows = (size_t) block_size + 1;
        const size_t lilicorr_slots = (size_t) n_seq * lilicorr_rows;
        lilicorr_embd.resize(lilicorr_slots * (size_t) n_embd_dec);
        lilicorr_pos.assign(lilicorr_slots, -1);

        // the context features are read back from h_nextn after a host copy injection
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ false,
            /* .dev_features     = */ false,
            /* .nextn_masked     = */ false,
        });
    }

protected:
    void store_context_features(llama_seq_id seq_id, int32_t n_chunk) override {
        // Ordinary DFlash can write to the KV cache, but LiliCorr needs to store embeddings across sequences.
        const float * projected = llama_get_embeddings_nextn(params.ctx_dft);
        if (projected) {
            const size_t seq_offset = (size_t) seq_id * lilicorr_rows;
            const llama_pos pos_min = std::max(0, batch_inject.tokens.back().pos[0] - block_size);
            for (int32_t i = 0; i < n_chunk; ++i) {
                const llama_pos pos = batch_inject.tokens[i].pos[0];
                if (pos < pos_min) {
                    continue;
                }
                const size_t slot = seq_offset + (size_t) pos % lilicorr_rows;
                std::memcpy(lilicorr_embd.data() + slot * (size_t) n_embd_dec,
                        projected + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
                lilicorr_pos[slot] = pos;
            }
        }
    }

public:
    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts, all blocks have the same size
        std::vector<int32_t> i_block_beg(n_seq, -1);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            if ((dp.pos0 <= 0 ||
                    lilicorr_pos[(size_t) seq_id*lilicorr_rows + (size_t) (dp.pos0 - 1)%lilicorr_rows] != dp.pos0 - 1)) {
                // An empty/legacy checkpoint has no projected frontier. Let the
                // target advance once so process() can populate it, never use a stale row.
                continue;
            }

            // the scorer reads a full block
            i_block_beg[seq_id] = batch.size();
            for (int32_t i = 0; i < block_size; ++i) {
                const int32_t idx = batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
                // For LiliCorr drafting batch, set state embeddings for use in the associated transformer head.
                const llama_pos pos = dp.pos0 - 1;
                const size_t slot = (size_t) seq_id * lilicorr_rows + (size_t) pos % lilicorr_rows;
                batch.set_embd_state(idx, { lilicorr_embd.data() + slot * (size_t) n_embd_dec, 1, (size_t) n_embd_dec });
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg = i_block_beg[seq_id];

            auto & result = *dp.result;

            const float * lattice = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(lattice && "LiliCorr scorer produced no lattice");

            int32_t predecessor = 0;
            for (int32_t i = 1; i < params.n_max + 1; ++i) {
                const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                const int32_t top_k = lilicorr_top_k;
                const float * scores = row + top_k + (size_t) predecessor * top_k;

                predecessor = (int32_t) std::distance(scores,
                        std::max_element(scores, scores + top_k));
                if (params.p_min > 0.0f) {
                    // softmax(scores) at the argmax, i.e. 1 / sum(exp(s_k - s_max))
                    float sum = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) {
                        sum += std::exp(scores[k] - scores[predecessor]);
                    }
                    if (1.0f / sum < params.p_min) {
                        break;
                    }
                }
                result.push_back((llama_token) row[predecessor]);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }
    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return false;
        }
        const uint32_t header[] = { 0x5252434c, 1, uint32_t(n_embd_dec), uint32_t(lilicorr_rows), uint32_t(lilicorr_top_k) }; // LCRR v1
        const size_t positions_size = lilicorr_rows*sizeof(llama_pos);
        const size_t embeddings_size = lilicorr_rows*size_t(n_embd_dec)*sizeof(float);
        data.resize(sizeof(header) + positions_size + embeddings_size);
        std::memcpy(data.data(), header, sizeof(header));
        std::memcpy(data.data() + sizeof(header), lilicorr_pos.data() + size_t(seq_id)*lilicorr_rows, positions_size);
        std::memcpy(data.data() + sizeof(header) + positions_size,
                lilicorr_embd.data() + size_t(seq_id)*lilicorr_rows*size_t(n_embd_dec), embeddings_size);
        return true;
    }

    bool validate_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) const override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return false;
        }
        if (data.empty()) {
            return true;
        }
        const uint32_t header[] = { 0x5252434c, 1, uint32_t(n_embd_dec), uint32_t(lilicorr_rows), uint32_t(lilicorr_top_k) };
        const size_t expected_size = sizeof(header) + lilicorr_rows*sizeof(llama_pos) +
                lilicorr_rows*size_t(n_embd_dec)*sizeof(float);
        if (data.size() != expected_size || std::memcmp(data.data(), header, sizeof(header)) != 0) {
            return false;
        }
        for (size_t i = 0; i < lilicorr_rows; ++i) {
            llama_pos pos;
            std::memcpy(&pos, data.data() + sizeof(header) + i*sizeof(pos), sizeof(pos));
            if (pos < -1 || (pos >= 0 && size_t(pos)%lilicorr_rows != i)) {
                return false;
            }
        }
        return true;
    }

    bool set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (!validate_state(seq_id, data)) {
            return false;
        }
        auto * positions = lilicorr_pos.data() + size_t(seq_id)*lilicorr_rows;
        auto * embeddings = lilicorr_embd.data() + size_t(seq_id)*lilicorr_rows*size_t(n_embd_dec);
        if (data.empty()) {
            std::fill_n(positions, lilicorr_rows, -1);
            std::fill_n(embeddings, lilicorr_rows*size_t(n_embd_dec), 0.0f);
        } else {
            constexpr size_t header_size = 5*sizeof(uint32_t);
            const size_t positions_size = lilicorr_rows*sizeof(llama_pos);
            std::memcpy(positions, data.data() + header_size, positions_size);
            std::memcpy(embeddings, data.data() + header_size + positions_size,
                    lilicorr_rows*size_t(n_embd_dec)*sizeof(float));
        }
        return true;
    }


};

struct common_speculative_impl_draft_mtp : public common_speculative_impl {
    common_params_speculative_draft params; // reuses the draft-model params slot (ctx_tgt/ctx_dft)

    common_batch batch;

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd = 0;

    // One MTP draft driver, three modes (set once in the ctor):
    //   is_mem_shared (gemma4): shares the target KV, runs all heads in one graph.
    //   chain_heads (step35): n_mtp_layers trained heads, one per draft step.
    //   neither (qwen35 / qwen35moe): a single trained MTP head.
    int32_t n_mtp_layers  = 1;
    bool    is_mem_shared = false;   // gemma4
    bool    chain_heads   = false;   // derived in the ctor: n_mtp_layers > 1 && !is_mem_shared

    // Per-sequence cross-batch carryover: pair (h_p, x_{p+1}) at MTP pos p+1.
    // The last h-row of one process() call needs the first token of the NEXT
    // call to pair with, so it's stashed here until that next call fires.
    std::vector<std::vector<float>> pending_h;   // [n_seq][n_embd]

    std::vector<int32_t> i_batch_beg;
    std::vector<int32_t> i_batch_end;

    // Hidden rows from the most recent target verification batch, grouped by seq.
    // Row 0 corresponds to the sampled token, row N to the Nth accepted draft token.
    std::vector<std::vector<float>> verify_h;
    std::vector<int32_t> verify_h_rows;

    std::vector<int>                i_last;
    std::vector<std::vector<float>> chain_h;

    // target h rows on the device (llama_set_embeddings_nextn_dev): the catch-up in process() reads row k - 1 of the last
    // target decode in place, and row n_batch_tgt + seq_id for the first token of seq_id, uploaded from pending_h
    // pending_h stays on the host: process() and accept() fetch it before the next target decode overwrites the rows
    bool    dev_rows    = false;
    int32_t n_batch_tgt = 0;
    std::vector<int32_t> verify_row0; // [n_seq] device row of the first verify row, see verify_h_rows

    common_speculative_impl_draft_mtp(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "MTP requires ctx_tgt and ctx_dft to be set");

        n_embd = llama_model_n_embd_out(llama_get_model(ctx_dft));
        GGML_ASSERT(n_embd == llama_model_n_embd_out(llama_get_model(ctx_tgt)) &&
                "MTP input row width must match the target h_nextn width");
        n_mtp_layers = std::max(1, (int) llama_model_n_layer_nextn(llama_get_model(ctx_dft)));

        SPC_TRC("%s", "adding speculative implementation 'draft-mtp'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%.2f, n_embd=%d, backend_sampling=%d\n", this->params.n_max, this->params.n_min, this->params.p_min, n_embd, (int) this->params.backend_sampling);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        char arch[64] = {0};
        llama_model_meta_val_str(llama_get_model(ctx_dft), "general.architecture", arch, sizeof(arch));
        is_mem_shared = llama_get_ctx_other(ctx_dft) == ctx_tgt && std::strcmp(arch, "gemma4-assistant") == 0;
        chain_heads   = n_mtp_layers > 1 && !is_mem_shared;

        llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ is_mem_shared);
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        if (chain_heads) {
            this->params.n_max = std::min(this->params.n_max, n_mtp_layers);

            chain_h.assign(n_seq, {});
            for (auto & c : chain_h) {
                c.reserve((size_t) (this->params.n_max + 1) * n_embd);
            }
        }
        this->n_max = this->params.n_max;

        pending_h.assign(n_seq, std::vector<float>(n_embd, 0.0f));

        i_last.assign(n_seq, -1);
        i_batch_beg.assign(n_seq, -1);
        i_batch_end.assign(n_seq, -1);

        verify_h.assign(n_seq, {});
        verify_h_rows.assign(n_seq, 0);

        n_batch_tgt = (int32_t) llama_n_batch(ctx_tgt);
        verify_row0.assign(n_seq, -1);

        // shared memory and chained heads keep the host rows
        if (!is_mem_shared && !chain_heads) {
            dev_rows = llama_set_embeddings_nextn_dev(ctx_tgt, true) && llama_set_ctx_state_src(ctx_dft, ctx_tgt);
            if (!dev_rows) {
                llama_set_ctx_state_src(ctx_dft, nullptr);
                llama_set_embeddings_nextn_dev(ctx_tgt, false);
            }
        }
        SPC_TRC("- target h rows on the device: %s\n", dev_rows ? "yes" : "no");
    }

    ~common_speculative_impl_draft_mtp() override {
        auto * ctx_dft = this->params.ctx_dft;
        if (dev_rows) {
            llama_set_ctx_state_src(ctx_dft, nullptr);
            llama_set_embeddings_nextn_dev(this->params.ctx_tgt, false);
        }
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    // Reset carry before processing a sequence from position zero. Nonzero
    // continuations retain the carry restored with their prompt checkpoint.
    void reset_seq_state(llama_seq_id seq_id) {
        if (seq_id < 0 || (size_t) seq_id >= pending_h.size()) {
            return;
        }
        std::fill(pending_h[seq_id].begin(), pending_h[seq_id].end(), 0.0f);
        if ((size_t) seq_id < verify_h.size()) {
            verify_h[seq_id].clear();
        }
        if ((size_t) seq_id < verify_h_rows.size()) {
            verify_h_rows[seq_id] = 0;
        }
        if ((size_t) seq_id < i_last.size()) {
            i_last[seq_id] = -1;
        }
        if ((size_t) seq_id < chain_h.size()) {
            chain_h[seq_id].clear();
        }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max_any(llama_get_memory(ctx_dft), seq_id);

        if (pos_max < N - 1 && !is_mem_shared) {
            SPC_WRN("ctx_dft pos_max=%d < N-1=%d - "
                    "process() hook may not have run on every prefill ubatch "
                    "(need_embd / output flag on every prompt position?). "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 1);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() && !batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // remember the first and last batch index for each sequence
        std::fill(i_batch_beg.begin(), i_batch_beg.end(), -1);
        std::fill(i_batch_end.begin(), i_batch_end.end(), -1);

        for (int k = 0; k < n_tokens; ++k) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (batch_in.tokens[k].seq_id == seq_id) {
                    i_batch_end[seq_id] = k;
                    if (i_batch_beg[seq_id] < 0) {
                        i_batch_beg[seq_id] = k;
                    }
                }
            }
        }

        // begin() is called after prefill, so resetting there would discard
        // the final prompt hidden state needed by the first draft.
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const int32_t first = i_batch_beg[seq_id];
            if (first >= 0 && batch_in.tokens[first].pos[0] == 0) {
                reset_seq_state(seq_id);
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        // if kv is shared with target (e.g Gemma4), then we can skip this catch-up decode
        if (!is_mem_shared) {
            batch.clear();

            // pair each token with the tgt embedding shifted right by one position, and
            // the first token of each sequence with the pending embedding from a previous run
            // assumes that the tokens in the batch are sequential for each sequence
            // i.e. we cannot have seq_id like this: [0, 0, 0, 1, 1, 0, 1, 1]
            //                                                       ^--- this is a problem
            // TODO:this is generally true, but would be nice to assert it
            if (dev_rows) {
                GGML_ASSERT(n_tokens <= n_batch_tgt && "the target batch exceeds the h_nextn device buffer");
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (i_batch_beg[seq_id] >= 0) {
                        llama_set_embeddings_nextn_rows(ctx_tgt, n_batch_tgt + seq_id, 1, pending_h[seq_id].data());
                    }
                }
            }

            const float * h_tgt = dev_rows ? nullptr : llama_get_embeddings_nextn(ctx_tgt);

            for (int k = 0; k < n_tokens; ++k) {
                const auto & t = batch_in.tokens[k];

                const llama_seq_id seq_id = t.seq_id;

                // vision tokens carry an embedding instead of an id
                const int32_t idx = t.id != LLAMA_TOKEN_NULL
                    ? batch.add(t.id, t.pos[0], seq_id, false)
                    : batch.add_embd(t.embd, t.pos.data(), seq_id, false);

                if (dev_rows) {
                    batch.set_embd_state_row(idx, k == i_batch_beg[seq_id] ? n_batch_tgt + seq_id : k - 1);
                    continue;
                }

                const float * h_row = k == i_batch_beg[seq_id]
                    ? pending_h[seq_id].data()
                    : h_tgt + (size_t) (k - 1) * n_embd;

                batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
            }

            auto * mem_dft = llama_get_memory(ctx_dft);

            bool ok = true;
            for (int head = 0; head < n_mtp_layers; ++head) {
                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340/changes#r3413498544
                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                        if (i_batch_beg[seq_id] < 0) {
                            continue;
                        }
                        llama_memory_seq_rm(mem_dft, seq_id, batch_in.tokens[i_batch_beg[seq_id]].pos[0], -1);
                    }
                    llama_set_nextn_layer_offset(ctx_dft, head);
                }

                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                if (rc != 0) {
                    SPC_ERR("llama_process(ctx_dft) head=%d failed rc=%d (pos=%d)\n",
                            head, (int) rc, (int) batch_in.tokens[0].pos[0]);
                    ok = false;
                    break;
                }
            }

            if (chain_heads) {
                llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
            }
            if (!ok) {
                return false;
            }
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_end[seq_id] < 0) {
                continue;
            }

            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
            if (is_mem_shared && !batch_in.tokens[i_batch_end[seq_id]].output) {
                verify_h_rows[seq_id] = 0;
                continue;
            }

            const bool all_rows_output = std::all_of(
                    batch_in.tokens.begin() + i_batch_beg[seq_id],
                    batch_in.tokens.begin() + i_batch_end[seq_id] + 1,
                    [](const common_batch::token & token) { return token.output; });
            const int32_t h_rows = is_mem_shared && !all_rows_output ? 1 : n_rows;
            const int32_t h_offset = is_mem_shared && !all_rows_output ? i_batch_end[seq_id] : i_batch_beg[seq_id];

            verify_h_rows[seq_id] = h_rows;

            if (dev_rows) {
                // the rows stay on the device until the next target decode, only the pending row comes to the host
                verify_row0[seq_id] = h_offset;
                llama_get_embeddings_nextn_rows(ctx_tgt, h_offset + h_rows - 1, 1, pending_h[seq_id].data());
                continue;
            }

            verify_h[seq_id].resize((size_t) h_rows * n_embd);

            for (int32_t i = 0; i < h_rows; ++i) {
                const float * h = llama_get_embeddings_nextn_ith(ctx_tgt, h_offset + i);
                std::memcpy(verify_h[seq_id].data() + (size_t) i * n_embd, h, row_bytes);
            }

            std::memcpy(pending_h[seq_id].data(),
                    verify_h[seq_id].data() + (size_t) (h_rows - 1) * n_embd, row_bytes);
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            const int32_t idx = batch.add(dp.id_last, dp.pos0, seq_id, true);
            batch.set_embd_state(idx, { pending_h[seq_id].data(), 1, (size_t) n_embd });

            i_last[seq_id] = idx;

            if (chain_heads) {
                chain_h[seq_id].assign(pending_h[seq_id].begin(), pending_h[seq_id].end());
            }
        }

        int i = 0;

        while (n_drafting > 0) {
            // each step decodes under a different head, i.e. a different decoder layer, and
            // KV is per layer. process() filled this layer's KV only for positions < pos0
            // (prompt + accepted prefix) — nothing in the draft region yet. so reset the
            // draft region (the seq_rm lower bound is pos0, leaving the prompt KV intact)
            // and select head i so it rebuilds its own layer's KV there; decoding just the
            // latest token would leave its attention reading cells only another head wrote.
            if (chain_heads) {
                auto * mem_dft = llama_get_memory(ctx_dft);
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (drafting[seq_id]) {
                        llama_memory_seq_rm(mem_dft, seq_id, dparams[seq_id].pos0, -1);
                    }
                }
                llama_set_nextn_layer_offset(ctx_dft, i);
            }

            int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            // rebuild the batch for the next step: the growing-KV paths re-add only the
            // new token (the KV already holds the prefix), while chained heads re-add the
            // whole prefix at the next head. dropped sequences are simply not re-added.
            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_last[seq_id], true);
                const float * h_row = llama_get_embeddings_nextn_ith(ctx_dft, i_last[seq_id]);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                if (params.n_max <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340#discussion_r3448031546
                    chain_h[seq_id].insert(chain_h[seq_id].end(), h_row, h_row + n_embd);

                    const int n_rows = (int) result.size() + 1; // id_last + tokens drafted so far
                    for (int t = 0; t < n_rows; ++t) {
                        const llama_token tok = (t == 0) ? dp.id_last : result[t - 1];
                        const int32_t idx = batch.add(tok, dp.pos0 + t, seq_id, t == n_rows - 1);
                        batch.set_embd_state(idx, { chain_h[seq_id].data() + (size_t) t * n_embd, 1, (size_t) n_embd });
                        i_last[seq_id] = idx;
                    }
                } else if (is_mem_shared) {
                    // note: with shared memory (e.g. Gemma4 assistants) we use the same position for all draft tokens
                    // ref: https://github.com/huggingface/transformers/blob/effde20942e3f82a1b97449f60b3a48c5ff96145/docs/source/en/model_doc/gemma4_assistant.md?plain=1#L36-L37
                    const int32_t idx = batch.add(id, dp.pos0, seq_id, true);
                    batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                    i_last[seq_id] = idx;
                } else {
                    const int32_t idx = batch.add(id, dp.pos0 + i + 1, seq_id, true);
                    batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                    i_last[seq_id] = idx;
                }
            }

            if (batch.size() == 0) {
                break;
            }

            ++i;
        }

        if (chain_heads) {
            llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_h_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_h = std::min<int32_t>(n_accepted, n_rows - 1);
        if (dev_rows) {
            // process() already fetched the last row
            if (i_h != n_rows - 1) {
                llama_get_embeddings_nextn_rows(params.ctx_tgt, verify_row0[seq_id] + i_h, 1, pending_h[seq_id].data());
            }
            return;
        }
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        std::memcpy(pending_h[seq_id].data(), verify_h[seq_id].data() + (size_t) i_h * n_embd, row_bytes);
    }
    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq ||
                pending_h[seq_id].size() != (size_t) n_embd) {
            return false;
        }

        constexpr uint32_t magic   = 0x3150544d; // MTP1
        constexpr uint32_t version = 1;
        const uint32_t width = uint32_t(n_embd);
        const size_t header_size = sizeof(magic) + sizeof(version) + sizeof(width);
        const size_t row_size = (size_t) n_embd * sizeof(float);

        data.resize(header_size + row_size);
        uint8_t * dst = data.data();
        std::memcpy(dst, &magic, sizeof(magic));
        dst += sizeof(magic);
        std::memcpy(dst, &version, sizeof(version));
        dst += sizeof(version);
        std::memcpy(dst, &width, sizeof(width));
        dst += sizeof(width);
        std::memcpy(dst, pending_h[seq_id].data(), row_size);
        return true;
    }

    bool validate_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) const override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return false;
        }
        if (data.empty()) {
            return true;
        }

        constexpr uint32_t expected_magic   = 0x3150544d; // MTP1
        constexpr uint32_t expected_version = 1;
        constexpr size_t header_size = sizeof(uint32_t) * 3;
        if (data.size() != header_size + (size_t) n_embd * sizeof(float)) {
            return false;
        }

        uint32_t magic;
        uint32_t version;
        uint32_t width;
        std::memcpy(&magic,   data.data(),                      sizeof(magic));
        std::memcpy(&version, data.data() + sizeof(uint32_t),   sizeof(version));
        std::memcpy(&width,   data.data() + sizeof(uint32_t)*2, sizeof(width));
        return magic == expected_magic && version == expected_version && width == uint32_t(n_embd);
    }

    bool set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (!validate_state(seq_id, data)) {
            return false;
        }

        verify_h[seq_id].clear();
        verify_h_rows[seq_id] = 0;
        i_last[seq_id] = -1;
        if (data.empty()) {
            std::fill(pending_h[seq_id].begin(), pending_h[seq_id].end(), 0.0f);
            return true;
        }

        constexpr size_t header_size = sizeof(uint32_t) * 3;
        std::memcpy(pending_h[seq_id].data(), data.data() + header_size,
                (size_t) n_embd * sizeof(float));
        return true;
    }

    bool draft_memory_is_shared() const override {
        return is_mem_shared;
    }
};

// state of self-speculation (simple implementation, not ngram-map)
struct common_speculative_impl_ngram_simple : public common_speculative_impl {
    common_params_speculative_ngram_map params;

    // shared across all sequences
    common_ngram_simple_config config;

    common_speculative_impl_ngram_simple(
            const common_params_speculative & params, uint32_t n_seq,
            common_ngram_simple_config config)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, n_seq, params.ngram_simple.size_m)
        , params(params.ngram_simple)
        , config(config)
    {
        SPC_TRC("%s", "adding speculative implementation 'ngram-simple'\n");
        SPC_TRC("- size_n=%d, size_m=%d, min_hits=%d\n",
                this->params.size_n, this->params.size_m, this->params.min_hits);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            *dp.result = common_ngram_simple_draft(config, *dp.prompt, dp.id_last);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

// Draft the longest prefix whose next token is forced by a singleton native
// GBNF mask. Every proposal still passes through the ordinary target verifier.
struct common_speculative_impl_grammar_forced : public common_speculative_impl {
    common_params_speculative_grammar_forced params;

    common_speculative_impl_grammar_forced(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_GRAMMAR_FORCED, n_seq, params.grammar_forced.n_max)
        , params(params.grammar_forced) {
        SPC_TRC("adding speculative implementation 'grammar-forced' (n_max=%d)\n", this->params.n_max);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {}
    bool process(const common_batch & /*batch*/) override { return true; }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting || !dp.sampler || params.n_max <= 0 || dp.n_max <= 0) {
                continue;
            }

            const size_t limit = std::min((size_t) params.n_max, (size_t) dp.n_max);
            if (limit == 0 || !dp.result) {
                continue;
            }

            const auto forced = common_sampler_grammar_forced_prefix(dp.sampler, limit, *dp.result);
            static bool logged = false;
            if (!logged) {
                logged = true;
                SPC_INF("grammar-forced probe: stop=%d n_tokens=%zu limit=%zu\n",
                        int(forced.stop), forced.n_tokens, limit);
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {}
};

struct common_speculative_impl_ngram_map_k : public common_speculative_impl {
    // n_seq configs
    std::vector<common_ngram_map> config;

    common_speculative_impl_ngram_map_k(
            const common_ngram_map & config,
            uint32_t n_seq)
        : common_speculative_impl(config.key_only ? COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K
            : COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, n_seq, config.size_value)
    {
        for (uint32_t i = 0; i < n_seq; i++) {
            this->config.push_back(config);
        }

        SPC_TRC("adding speculative implementation '%s'\n", common_speculative_type_to_str(this->type).c_str());
        SPC_TRC("- size_key=%d, size_value=%d, key_only=%d, min_hits=%d\n",
                config.size_key, config.size_value, config.key_only, config.min_hits);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        GGML_ASSERT(seq_id < (llama_seq_id) n_seq);

        common_ngram_map_begin(config[seq_id], prompt);
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_ngram_map_draft(config[seq_id], *dp.prompt, dp.id_last, *dp.result);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        GGML_ASSERT((seq_id < (llama_seq_id) config.size()));

        if (is_other) {
            return;
        }

        common_ngram_map_accept(config[seq_id], n_accepted);
    }
};

struct common_speculative_impl_ngram_mod : public common_speculative_impl {
    static constexpr size_t table_entries = 4*1024*1024;
    common_params_speculative_ngram_mod params;

    // shared across all sequences
    common_ngram_mod mod;

    // enable trace logging if LLAMA_TRACE is set
    const bool verbose;

    struct seq_info {
        // the last position in the prompt that was added to the ngram container
        size_t i_last = 0;

        // length of the last drafted n-gram (number of tokens returned by draft)
        size_t n_draft_last = 0;

        // consecutive accept rounds with low acceptance fraction (< 0.5)
        int n_low = 0;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_mod(
            const common_params_speculative & params,
            uint32_t n_seq)
        : common_speculative_impl_ngram_mod(params.ngram_mod, n_seq, std::getenv("LLAMA_TRACE") != nullptr) {}

    common_speculative_impl_ngram_mod(
            const common_params_speculative_ngram_mod & params,
            uint32_t n_seq, bool verbose)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, n_seq, params.n_max)
        , params(params)
        , mod(params.n_match, table_entries)
        , verbose(verbose) {
        static_assert(sizeof(llama_token) == sizeof(common_ngram_mod::entry_t));

        SPC_TRC("%s", "adding speculative implementation 'ngram-mod'\n");
        SPC_TRC("- n_match=%d, n_max=%d, n_min=%d\n",
                this->params.n_match, this->params.n_max, this->params.n_min);
        SPC_TRC("- mod size=%zu (%.3f MB)\n",
                mod.size(), (float)(mod.size_bytes())/1024/1024);

        if (this->params.n_match < 16) {
            SPC_WRN("ngram_mod n_match=%d is too small - poor quality is possible, "
                    "see: https://github.com/ggml-org/llama.cpp/pull/19164\n", this->params.n_match);
        }

        sinfos.resize(n_seq);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        auto & sinfo = sinfos[seq_id];

        sinfo.i_last = 0;
        sinfo.n_draft_last = 0;

        const size_t n = mod.get_n();
        if (prompt.size() < n) {
            return;
        }

        for (size_t i = 0; i < prompt.size() - n; ++i) {
            mod.add(prompt.data() + i);
        }

        sinfo.i_last = prompt.size() - n;

        const double f = (double)mod.get_used() / (double)mod.size();
        SPC_TRC("ngram_mod occupancy = %zu/%zu (%.2f)\n", mod.get_used(), mod.size(), f);

        constexpr double f_thold = 0.25;
        if (f > f_thold) {
            SPC_WRN("ngram_mod occupancy %.2f exceeds threshold (%.2f) - resetting\n", f, f_thold);

            mod.reset();
        }
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        sinfo.n_draft_last = 0;

        const size_t cur_len = prompt.size();
        if (cur_len < mod.get_n()) {
            return;
        }

        const size_t n = mod.get_n();

        // add new ngrams in chunks
        if (sinfo.i_last + 32 < cur_len) {
            for (size_t i = sinfo.i_last; i < cur_len - n; ++i) {
                mod.add(prompt.data() + i);
            }

            sinfo.i_last = cur_len - n;
        }

        result.resize(n + params.n_max);
        for (size_t i = 0; i < n - 1; ++i) {
            result[i] = prompt.at(cur_len - n + 1 + i);
        }
        result[n - 1] = dparams.id_last;

        for (int i = 0; i < params.n_max; ++i) {
            const llama_token token = mod.get(result.data() + i);
            if (token == common_ngram_mod::EMPTY) {
                if (i < params.n_min) {
                    result.clear();
                    return;
                }

                result.resize(n + i);
                break;
            }
            result[n + i] = token;
        }

        // only return the m tokens that were drafted
        for (size_t i = 0; n + i < result.size(); ++i) {
            result[i] = result[n + i];
        }
        result.resize(result.size() - n);

        // store length of drafted n-gram for later acceptance analysis
        sinfo.n_draft_last = result.size();
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (is_other) {
            return;
        }

        auto & sinfo = sinfos[seq_id];

        // compute acceptance fraction if we have a recorded draft length
        if (sinfo.n_draft_last > 0) {
            const double f_acc = (double)n_accepted / (double)sinfo.n_draft_last;
            if (f_acc < 0.25) {
                sinfo.n_low++;
                if (sinfo.n_low >= 5) {
                    if (verbose) {
                        SPC_TRC("low acceptance streak (%d) - resetting ngram_mod\n", sinfo.n_low);
                    }

                    mod.reset();
                    sinfo.n_low = 0;
                    sinfo.i_last = 0;
                }
            } else {
                sinfo.n_low = 0;
            }
        }
    }
};

struct common_speculative_impl_ngram_cache : public common_speculative_impl {
    common_params_speculative_ngram_cache params;

    uint16_t n_draft;

    struct seq_info {
        size_t cache_size = 0; // number of tokens in n-gram cache

        common_ngram_cache ngram_cache_context;
        common_ngram_cache ngram_cache_dynamic;
        common_ngram_cache ngram_cache_static;
        common_ngram_cache ngram_cache_archive;
        std::string ngram_cache_archive_scope;
        size_t ngram_cache_archive_tokens = 0;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_cache(
            const common_params_speculative & params,
            uint32_t n_seq,
            uint16_t n_draft)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, n_seq, n_draft)
        , params(params.ngram_cache)
        , n_draft(n_draft)
    {
        const auto & ngram = params.ngram_cache;

        SPC_TRC("%s", "adding speculative implementation 'ngram-cache'\n");
        SPC_TRC("- n_draft=%d, cache_static=%s, cache_dynamic=%s\n",
                n_draft,
                ngram.lookup_cache_static.empty() ? "none" : ngram.lookup_cache_static.c_str(),
                ngram.lookup_cache_dynamic.empty() ? "none" : ngram.lookup_cache_dynamic.c_str());

        sinfos.resize(n_seq);

        if (!ngram.lookup_cache_static.empty()) {
            try {
                auto ngram_cache_static = common_ngram_cache_load(ngram.lookup_cache_static);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_static = ngram_cache_static;
                }
            } catch (const std::ifstream::failure &) {
                SPC_ERR("failed to open static lookup cache: %s\n", ngram.lookup_cache_static.c_str());
                GGML_ABORT("Couldn't read static lookup cache");
            }
        }

        if (!ngram.lookup_cache_dynamic.empty()) {
            try {
                auto ngram_cache_dynamic = common_ngram_cache_load(ngram.lookup_cache_dynamic);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_dynamic = ngram_cache_dynamic;
                }
            } catch (const std::ifstream::failure &) {
                std::error_code ec;
                const bool exists = std::filesystem::exists(ngram.lookup_cache_dynamic, ec);
                if (!exists && !ec) {
                    // missing file is created on destruction
                    SPC_WRN("dynamic lookup cache file does not exist: %s, starting with empty cache\n",
                            ngram.lookup_cache_dynamic.c_str());
                } else {
                    SPC_ERR("failed to open dynamic lookup cache: %s\n", ngram.lookup_cache_dynamic.c_str());
                    GGML_ABORT("Couldn't read dynamic lookup cache");
                }
            }
        }
    }

    ~common_speculative_impl_ngram_cache() override {
        if (params.lookup_cache_dynamic.empty() || sinfos.empty()) {
            return;
        }

        auto & dynamic_cache = sinfos.front().ngram_cache_dynamic;
        for (auto & sinfo : sinfos) {
            common_ngram_cache_merge(dynamic_cache, sinfo.ngram_cache_context);
        }

        SPC_INF("saving dynamic lookup cache at %s\n", params.lookup_cache_dynamic.c_str());
        common_ngram_cache_save(dynamic_cache, params.lookup_cache_dynamic);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        sinfos[seq_id].cache_size = 0;
        sinfos[seq_id].ngram_cache_archive.clear();
        sinfos[seq_id].ngram_cache_archive_scope.clear();
        sinfos[seq_id].ngram_cache_archive_tokens = 0;
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        llama_tokens inp;
        inp.reserve(prompt.size() + 1);
        for (size_t j = 0; j < prompt.size(); ++j) {
            inp.push_back(prompt[j]);
        }
        inp.push_back(dparams.id_last);

        if (sinfo.cache_size < inp.size()) {
            // Update context ngram cache with the full history so n-grams
            // ending at the new tokens have their preceding context
            common_ngram_cache_update(
                    sinfo.ngram_cache_context,
                    LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                    inp, inp.size() - sinfo.cache_size, false);
            sinfo.cache_size = inp.size();
        }

        result.push_back(dparams.id_last);

        common_ngram_cache_draft(
                inp, result, n_draft, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                sinfo.ngram_cache_context,
                sinfo.ngram_cache_dynamic,
                sinfo.ngram_cache_static,
                &sinfo.ngram_cache_archive);

        if (result.size() > 0) {
            // delete first token in result (which is the id_last token)
            result.erase(result.begin());
        }
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }

    bool validate_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) const override {
        return seq_id >= 0 && static_cast<size_t>(seq_id) < sinfos.size() && data.empty();
    }

    bool set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (!validate_state(seq_id, data)) return false;
        auto & sinfo = sinfos[static_cast<size_t>(seq_id)];
        sinfo.cache_size = 0;
        sinfo.ngram_cache_context.clear();
        sinfo.ngram_cache_archive.clear();
        sinfo.ngram_cache_archive_scope.clear();
        sinfo.ngram_cache_archive_tokens = 0;
        return true;
    }
};

// Sources are authenticated by the server before installation. The transient
// index belongs to one sequence/request and is never a saved transcript or a
// substitute for target verification.
struct common_speculative_impl_archive_suffix : public common_speculative_impl {
    common_params_speculative_archive_suffix params;
    struct seq_info {
        common_suffix_automaton index;
        std::string scope;
        std::shared_ptr<const common_archive_suffix_provider> provider;
        uint32_t n_vocab = 0;
        uint64_t request_epoch = 1;
        uint64_t provider_revision = 0;
        bool epochs_valid = true;
    };
    std::vector<seq_info> sinfos;

    common_speculative_impl_archive_suffix(const common_params_speculative & p, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_ARCHIVE_SUFFIX, n_seq, p.archive_suffix.n_max)
        , params(p.archive_suffix), sinfos(n_seq) {}

    void clear(llama_seq_id seq_id) {
        auto & info = sinfos[size_t(seq_id)];
        info.index.clear();
        info.scope.clear();
        info.provider.reset();
        info.n_vocab = 0;
        if (info.provider_revision == std::numeric_limits<uint64_t>::max()) {
            info.epochs_valid = false;
        } else {
            ++info.provider_revision;
        }
    }
    void begin(llama_seq_id seq_id, const llama_tokens &) override {
        auto & info = sinfos[size_t(seq_id)];
        clear(seq_id);
        if (info.request_epoch == std::numeric_limits<uint64_t>::max()) {
            info.epochs_valid = false;
        } else {
            ++info.request_epoch;
        }
    }
    bool process(const common_batch &) override { return true; }
    void accept(llama_seq_id, uint16_t, bool) override {}
    bool validate_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) const override {
        return seq_id >= 0 && size_t(seq_id) < sinfos.size() && data.empty();
    }
    bool set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (!validate_state(seq_id, data)) return false;
        clear(seq_id);
        return true;
    }
    void restore_transient_provider(llama_seq_id seq_id,
            const std::shared_ptr<const common_archive_suffix_provider> & saved_provider,
            uint32_t saved_vocab,
            uint64_t saved_request_epoch, uint64_t saved_provider_revision) {
        auto & info = sinfos[size_t(seq_id)];
        const bool same_live_request = info.epochs_valid && saved_provider && info.provider == saved_provider &&
                info.n_vocab == saved_vocab &&
                info.request_epoch == saved_request_epoch && info.provider_revision == saved_provider_revision;
        info.index.clear();
        if (same_live_request) return;
        // A plan prepared before a request/provider change must never replace
        // or revoke that newer request's provider.
        if (info.request_epoch != saved_request_epoch || info.provider_revision != saved_provider_revision) return;
        clear(seq_id);
    }
    void draft(common_speculative_draft_params_vec & dparams) override {
        for (llama_seq_id seq_id = 0; seq_id < llama_seq_id(n_seq); ++seq_id) {
            auto & dp = dparams[size_t(seq_id)];
            if (!dp.drafting || dp.n_max <= 0 || !dp.prompt || !dp.result || dp.id_last < 0) continue;
            auto & info = sinfos[size_t(seq_id)];
            if (info.provider) {
                const size_t keep = std::min<size_t>(dp.prompt->size(), 8191);
                llama_tokens query(dp.prompt->end() - keep, dp.prompt->end());
                query.push_back(dp.id_last);
                const size_t depth = size_t(std::min(dp.n_max, params.n_max));
                llama_tokens tokens;
                size_t matched = 0;
                std::string error;
                bool found = false, provider_failed = false;
                try {
                    if (info.scope.empty() || info.provider->scope_key() != info.scope || !info.n_vocab) {
                        error = "archive suffix provider scope or vocabulary is invalid";
                        provider_failed = true;
                    } else {
                        const auto status = info.provider->draft_status(query, depth, tokens, matched, error);
                        found = status == common_archive_suffix_draft_status::match;
                        provider_failed = !error.empty() || status == common_archive_suffix_draft_status::error;
                        if (status != common_archive_suffix_draft_status::match &&
                                status != common_archive_suffix_draft_status::no_match &&
                                status != common_archive_suffix_draft_status::temporarily_unavailable) provider_failed = true;
                    }
                } catch (const std::exception & e) {
                    error = e.what();
                    provider_failed = true;
                } catch (...) {
                    error = "archive suffix provider failed";
                    provider_failed = true;
                }
                if (provider_failed || (!found && (!tokens.empty() || matched != 0)) ||
                        (found && (tokens.empty() || tokens.size() > depth || matched == 0 || matched > query.size() ||
                            std::any_of(tokens.begin(), tokens.end(), [&](llama_token token) {
                                return token < 0 || uint32_t(token) >= info.n_vocab;
                            })))) {
                    clear(seq_id);
                    dp.result->clear();
                    continue;
                }
                if (found && matched >= size_t(params.min_match)) {
                    *dp.result = std::move(tokens);
                }
                continue;
            }
            if (info.scope.empty() || info.index.token_count() == 0) continue;
            // No match can exceed the corpus. Avoid copying the complete
            // 500K context on every flight when the admitted corpus is short.
            const size_t keep = std::min(dp.prompt->size(), info.index.token_count());
            llama_tokens tail(dp.prompt->end() - keep, dp.prompt->end());
            tail.push_back(dp.id_last);
            common_suffix_automaton_match match;
            const size_t depth = size_t(std::min(dp.n_max, params.n_max));
            if (info.index.draft(tail, depth, match) && match.matched_tokens >= size_t(params.min_match)) {
                *dp.result = std::move(match.continuation);
            }
        }
    }
};

// A replay proposal is an exact continuation of a previously generated
// completion. The current request still supplies id_last and the target's
// ordinary verifier decides whether any continuation token is accepted.
struct common_speculative_impl_replay_memo : public common_speculative_impl {
    struct seq_info {
        std::shared_ptr<const common_speculative_replay_provider> provider;
        std::string scope;
        uint32_t n_vocab = 0;
        uint64_t request_epoch = 1;
        uint64_t provider_revision = 0;
        size_t cursor = 0;
        size_t last_draft_len = 0;
        bool epochs_valid = true;
    };
    std::vector<seq_info> sinfos;

    common_speculative_impl_replay_memo(const common_params_speculative & p, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_REPLAY_MEMO, n_seq, p.replay_memo.n_max), sinfos(n_seq) {}

    void revoke(seq_info & info) {
        info.provider.reset();
        info.scope.clear();
        info.n_vocab = 0;
        info.cursor = 0;
        info.last_draft_len = 0;
        if (info.provider_revision == std::numeric_limits<uint64_t>::max()) info.epochs_valid = false;
        else ++info.provider_revision;
    }
    void begin(llama_seq_id seq_id, const llama_tokens &) override {
        auto & info = sinfos[size_t(seq_id)];
        revoke(info);
        if (info.request_epoch == std::numeric_limits<uint64_t>::max()) info.epochs_valid = false;
        else ++info.request_epoch;
    }
    bool process(const common_batch &) override { return true; }
    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (is_other || seq_id < 0 || size_t(seq_id) >= sinfos.size()) return;
        auto & info = sinfos[size_t(seq_id)];
        if (!info.provider || !info.last_draft_len) return;
        // A partial verification means the model diverged from the memo.
        // Replaying from the divergent point would be an unsafe splice.
        if (size_t(n_accepted) != info.last_draft_len ||
                n_accepted > std::numeric_limits<size_t>::max() - info.cursor) {
            revoke(info);
            return;
        }
        info.cursor += n_accepted;
        info.last_draft_len = 0;
    }
    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (seq_id < 0 || size_t(seq_id) >= sinfos.size()) return false;
        const auto & info = sinfos[size_t(seq_id)];
        constexpr size_t fixed_size = 168;
        data.assign(fixed_size, 0);
        data[0] = 'R'; data[1] = 'P'; data[2] = 'L'; data[3] = 'Y';
        auto put32 = [&](size_t at, uint32_t v) { for (unsigned i=0;i<4;++i) data[at+i]=uint8_t(v>>(8*i)); };
        auto put64 = [&](size_t at, uint64_t v) { for (unsigned i=0;i<8;++i) data[at+i]=uint8_t(v>>(8*i)); };
        put32(4, 1); put32(8, info.provider ? 1u : 0u);
        put32(12, uint32_t(info.scope.size()));
        put64(16, info.request_epoch); put64(24, info.provider_revision); put64(32, info.cursor);
        if (info.scope.size() > 128) return false;
        std::copy(info.scope.begin(), info.scope.end(), data.begin()+40);
        return true;
    }
    bool validate_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) const override {
        if (seq_id < 0 || size_t(seq_id) >= sinfos.size()) return false;
        if (data.empty()) return true;
        if (data.size()!=168 ||
                data[0]!='R' || data[1]!='P' || data[2]!='L' || data[3]!='Y') return false;
        auto get32 = [&](size_t at) { uint32_t v=0; for(unsigned i=0;i<4;++i) v|=uint32_t(data[at+i])<<(8*i); return v; };
        auto get64 = [&](size_t at) { uint64_t v=0; for(unsigned i=0;i<8;++i) v|=uint64_t(data[at+i])<<(8*i); return v; };
        const uint32_t flags=get32(8), len=get32(12);
        if (get32(4)!=1 || flags>1 || len>128 || get64(16)==0 || get64(24)==std::numeric_limits<uint64_t>::max()) return false;
        for (size_t i=40+len;i<data.size();++i) if(data[i]!=0) return false;
        if (!flags && (len || get64(32)!=0)) return false;
        if (flags && !len) return false;
        return true;
    }
    void restore_provider(llama_seq_id seq_id,
            const std::shared_ptr<const common_speculative_replay_provider> & saved,
            const std::string & saved_scope, uint32_t saved_vocab,
            uint64_t saved_epoch, uint64_t saved_revision, const std::vector<uint8_t> & data) {
        auto & info=sinfos[size_t(seq_id)];
        if (data.empty()) {
            const bool same_live=info.epochs_valid && saved && info.provider==saved && info.scope==saved_scope &&
                info.n_vocab==saved_vocab && info.request_epoch==saved_epoch && info.provider_revision==saved_revision;
            if (same_live) { info.cursor=0; info.last_draft_len=0; return; }
            if(info.request_epoch==saved_epoch && info.provider_revision==saved_revision) revoke(info);
            return;
        }
        auto get64=[&](size_t at) { uint64_t v=0; if(data.size()==168) for(unsigned i=0;i<8;++i) v|=uint64_t(data[at+i])<<(8*i); return v; };
        const uint64_t restored_cursor=get64(32);
        const uint64_t restored_epoch=get64(16), restored_revision=get64(24);
        const bool same=info.epochs_valid && saved && info.provider==saved && info.scope==saved_scope &&
            info.n_vocab==saved_vocab && info.request_epoch==saved_epoch && info.provider_revision==saved_revision &&
            data.size()==168 && data[8]==1 && data[12]==saved_scope.size() &&
            restored_epoch==saved_epoch && restored_revision==saved_revision &&
            restored_cursor<=std::numeric_limits<size_t>::max() &&
            std::equal(saved_scope.begin(),saved_scope.end(),data.begin()+40);
        if (same) { info.cursor=size_t(restored_cursor); info.last_draft_len=0; return; }
        if(info.request_epoch==saved_epoch && info.provider_revision==saved_revision) revoke(info);
    }
    void draft(common_speculative_draft_params_vec & dparams) override {
        for (llama_seq_id seq=0; seq<llama_seq_id(n_seq); ++seq) {
            auto & dp=dparams[size_t(seq)];
            if (!dp.drafting || dp.n_max<=0 || !dp.result || dp.id_last<0) continue;
            auto & info=sinfos[size_t(seq)];
            info.last_draft_len=0;
            if (!info.provider) continue;
            if (!info.epochs_valid || info.scope.empty() || info.provider->scope_key()!=info.scope ||
                    info.provider->n_vocab()!=info.n_vocab || uint32_t(dp.id_last)>=info.n_vocab) {
                revoke(info); dp.result->clear(); continue;
            }
            llama_tokens proposal; std::string error;
            common_speculative_replay_status status=common_speculative_replay_status::error;
            try { status=info.provider->draft_after(info.cursor, dp.id_last,
                    size_t(std::min(dp.n_max,n_max)), proposal, error); }
            catch (...) { error="replay memo provider threw"; }
            if (!error.empty() || status==common_speculative_replay_status::error ||
                    (status!=common_speculative_replay_status::match && !proposal.empty()) ||
                    (status==common_speculative_replay_status::match &&
                        (proposal.empty() || proposal.size()>size_t(std::min(dp.n_max,n_max)) ||
                         std::any_of(proposal.begin(),proposal.end(),[&](llama_token t){return t<0 || uint32_t(t)>=info.n_vocab;})))) {
                revoke(info); dp.result->clear(); continue;
            }
            if (status==common_speculative_replay_status::match) {
                if (info.cursor==std::numeric_limits<size_t>::max()) { revoke(info); dp.result->clear(); continue; }
                ++info.cursor; // this target-sampled anchor is followed by the proposal.
                info.last_draft_len=proposal.size();
                *dp.result=std::move(proposal);
            } else if(status==common_speculative_replay_status::exhausted ||
                    status==common_speculative_replay_status::no_match || status==common_speculative_replay_status::error) {
                revoke(info); dp.result->clear();
            }
        }
    }
};

// CPU-only Simply-Scalable Speculative Decoding (SSSD): builds a bounded
// suffix-array index over prompt and self-output tokens on CPU (zero VRAM) and
// scales draft horizon by rolling acceptance rate. Distinct from SAM and ngram-mod.
struct common_speculative_impl_sssd : public common_speculative_impl {
    common_params_speculative_sssd params;
    struct state_wire {
        uint32_t magic;
        uint32_t version;
        double   ema_accept;
    };
    static_assert(sizeof(state_wire) == 16, "SSSD state_wire must remain fixed-size");
    static constexpr uint32_t state_magic   = 0x44535353u; // "SSSD"
    static constexpr uint32_t state_version = 1u;

    struct seq_info {
        // Incremental suffix automaton over a capped corpus window. The old
        // implementation rebuilt a suffix array with an O(n log n) sort on
        // every corpus change; at 42K populated tokens that rebuild alone cost
        // about 9 ms per generated token. Appending a token to a SAM is O(1)
        // amortized, so drafting no longer pays a per-round rebuild.
        struct sam_state {
            int32_t link       = -1;
            int32_t len        = 0;
            int32_t last_end   = -1; // corpus index of one occurrence's last token
            int32_t first_edge = -1;
        };
        struct sam_edge {
            llama_token token = 0;
            int32_t     next  = -1;
        };
        struct sam_trans {
            llama_token token  = 0;
            int32_t     state  = -1;
            int32_t     target = -1;
        };
        static constexpr size_t max_corpus_tokens = 65536;

        llama_tokens          corpus;
        std::vector<sam_state> states;
        std::vector<sam_edge>  edges;
        std::vector<sam_trans> trans;
        int32_t               sam_last = 0;

        double                ema_accept = 0.5;
        bool                  ema_restored = false;
        uint32_t              last_drafted = 0;
        // Acceptance-adaptive defaulting: rolling acceptance and break-even
        // tracking over drafted rounds. Drafting is suspended when the window
        // falls below the break-even ratio and re-probed with exponential
        // backoff, so prose at short depth (measured -10%) stops paying the
        // drafting overhead while repetitive work keeps it.
        uint64_t              win_drafted = 0;
        uint64_t              win_accepted = 0;
        uint32_t              probe_rounds = 0;
        uint32_t              probe_backoff = 64;
        uint32_t              resume_streak = 0;
        uint32_t              rounds = 0;
        bool                  suspended = false;
        uint64_t              n_suspend = 0;
        uint64_t              n_probe = 0;
        size_t                n_sa_rebuilds = 0;
        int64_t               t_sa_rebuild_us = 0;

        static uint64_t hash_transition(int32_t state, llama_token token) {
            uint64_t x = (uint64_t(uint32_t(state)) << 32) | uint32_t(token);
            x += 0x9e3779b97f4a7c15ULL;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
            return x ^ (x >> 31);
        }

        int32_t find_trans(int32_t state, llama_token token) const {
            if (trans.empty()) return -1;
            const size_t mask = trans.size() - 1;
            size_t slot = size_t(hash_transition(state, token)) & mask;
            for (;;) {
                const auto & entry = trans[slot];
                if (entry.state < 0) return -1;
                if (entry.state == state && entry.token == token) return entry.target;
                slot = (slot + 1) & mask;
            }
        }

        void insert_trans(int32_t state, llama_token token, int32_t target) {
            size_t mask = trans.size() - 1;
            size_t slot = size_t(hash_transition(state, token)) & mask;
            for (;;) {
                auto & entry = trans[slot];
                if (entry.state < 0) {
                    entry.state = state;
                    entry.token = token;
                    entry.target = target;
                    return;
                }
                if (entry.state == state && entry.token == token) {
                    entry.target = target;
                    return;
                }
                slot = (slot + 1) & mask;
            }
        }

        void rehash(size_t capacity) {
            std::vector<sam_trans> old = std::move(trans);
            trans.assign(capacity, sam_trans{});
            for (int32_t s = 0; s < int32_t(states.size()); ++s) {
                for (int32_t e = states[s].first_edge; e >= 0; e = edges[e].next) {
                    const llama_token token = edges[e].token;
                    // read the target from the old table before reinserting
                    const size_t omask = old.size() - 1;
                    size_t oslot = size_t(hash_transition(s, token)) & omask;
                    int32_t target = -1;
                    while (old[oslot].state >= 0) {
                        if (old[oslot].state == s && old[oslot].token == token) {
                            target = old[oslot].target;
                            break;
                        }
                        oslot = (oslot + 1) & omask;
                    }
                    insert_trans(s, token, target);
                }
            }
        }

        void set_trans(int32_t state, llama_token token, int32_t target) {
            if (trans.empty()) {
                trans.assign(1024, sam_trans{});
            }
            if ((edges.size() + 1) * 2 >= trans.size()) {
                rehash(trans.size() * 2);
            }
            const bool exists = find_trans(state, token) >= 0;
            insert_trans(state, token, target);
            if (!exists) {
                edges.push_back({token, states[size_t(state)].first_edge});
                states[size_t(state)].first_edge = int32_t(edges.size()) - 1;
            }
        }

        void extend(llama_token token, int32_t end) {
            const int32_t cur = int32_t(states.size());
            states.push_back(sam_state{});
            states[size_t(cur)].len = states[size_t(sam_last)].len + 1;
            states[size_t(cur)].last_end = end;
            int32_t p = sam_last;
            while (p >= 0 && find_trans(p, token) < 0) {
                set_trans(p, token, cur);
                p = states[size_t(p)].link;
            }
            if (p < 0) {
                states[size_t(cur)].link = 0;
            } else {
                const int32_t q = find_trans(p, token);
                if (states[size_t(p)].len + 1 == states[size_t(q)].len) {
                    states[size_t(cur)].link = q;
                } else {
                    const int32_t clone = int32_t(states.size());
                    states.push_back(states[size_t(q)]);
                    states[size_t(clone)].len = states[size_t(p)].len + 1;
                    states[size_t(clone)].first_edge = -1;
                    for (int32_t e = states[size_t(q)].first_edge; e >= 0; e = edges[size_t(e)].next) {
                        set_trans(clone, edges[size_t(e)].token, find_trans(q, edges[size_t(e)].token));
                    }
                    while (p >= 0 && find_trans(p, token) == q) {
                        set_trans(p, token, clone);
                        p = states[size_t(p)].link;
                    }
                    states[size_t(q)].link = clone;
                    states[size_t(cur)].link = clone;
                }
            }
            sam_last = cur;
        }

        void build_from_corpus() {
            const int64_t t0 = ggml_time_us();
            states.assign(1, sam_state{});
            edges.clear();
            trans.assign(1024, sam_trans{});
            sam_last = 0;
            for (size_t i = 0; i < corpus.size(); ++i) {
                extend(corpus[i], int32_t(i));
            }
            ++n_sa_rebuilds;
            t_sa_rebuild_us += std::max<int64_t>(0, ggml_time_us() - t0);
        }

        void append(llama_token token) {
            corpus.push_back(token);
            if (corpus.size() > max_corpus_tokens) {
                // The window slid: positions stored in last_end are relative to
                // the corpus start, so rebuild once instead of shifting them.
                // Keep 3/4 of the cap so the rebuild amortizes over the next
                // quarter window instead of repeating on every token.
                const size_t keep = max_corpus_tokens * 3 / 4;
                corpus.erase(corpus.begin(), corpus.begin() + ptrdiff_t(corpus.size() - keep));
                build_from_corpus();
            } else {
                extend(token, int32_t(corpus.size()) - 1);
            }
        }

        void reset() {
            SPC_DBG("sssd reset: ema %.3f -> 0.5\n", ema_accept);
            corpus.clear();
            states.assign(1, sam_state{});
            edges.clear();
            trans.assign(1024, sam_trans{});
            sam_last = 0;
            ema_accept = 0.5;
            ema_restored = false;
            last_drafted = 0;
            win_drafted = 0;
            win_accepted = 0;
            probe_rounds = 0;
            probe_backoff = 64;
            suspended = false;
        }
    };
    std::vector<seq_info> sinfos;

    common_speculative_impl_sssd(const common_params_speculative & p, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_SSSD, n_seq, p.sssd.n_max), params(p.sssd), sinfos(n_seq) {}

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        auto & info = sinfos[size_t(seq_id)];
        SPC_DBG("sssd begin seq=%d prompt=%zu ema=%.3f restored=%d\n", int(seq_id), prompt.size(), info.ema_accept, int(info.ema_restored));
        constexpr size_t seed_tail = 32768;
        if (prompt.size() > seed_tail) {
            info.corpus.assign(prompt.end() - seed_tail, prompt.end());
        } else {
            info.corpus = prompt;
        }
        info.build_from_corpus();
        if (!info.ema_restored) {
            info.ema_accept = 0.5;
        }
        info.ema_restored = false;
        info.last_drafted = 0;
        info.win_drafted = 0;
        info.win_accepted = 0;
        info.probe_rounds = 0;
        info.probe_backoff = 64;
        info.suspended = false;
    }

    bool process(const common_batch & batch) override {
        for (const auto & tok : batch.tokens) {
            const llama_seq_id sid = tok.seq_id;
            if (sid < 0 || size_t(sid) >= sinfos.size()) continue;
            if (tok.id == LLAMA_TOKEN_NULL) continue;
            sinfos[size_t(sid)].append(tok.id);
        }
        return true;
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (seq_id < 0 || size_t(seq_id) >= sinfos.size()) return false;
        const auto & info = sinfos[size_t(seq_id)];
        const state_wire w { state_magic, state_version, info.ema_accept };
        data.resize(sizeof(w));
        std::memcpy(data.data(), &w, sizeof(w));
        return true;
    }

    bool validate_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) const override {
        if (seq_id < 0 || size_t(seq_id) >= sinfos.size()) return false;
        if (data.empty()) return true;
        if (data.size() != sizeof(state_wire)) return false;
        state_wire w {};
        std::memcpy(&w, data.data(), sizeof(w));
        return w.magic == state_magic && w.version == state_version &&
                std::isfinite(w.ema_accept) && w.ema_accept >= 0.0 && w.ema_accept <= 1.0;
    }

    bool set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (!validate_state(seq_id, data)) return false;
        auto & info = sinfos[size_t(seq_id)];
        if (data.empty()) {
            info.reset();
            return true;
        }
        state_wire w {};
        std::memcpy(&w, data.data(), sizeof(w));
        info.ema_accept = w.ema_accept;
        info.ema_restored = true;
        info.last_drafted = 0;
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        for (llama_seq_id seq_id = 0; seq_id < llama_seq_id(n_seq); ++seq_id) {
            auto & dp = dparams[size_t(seq_id)];
            if (!dp.drafting || dp.n_max == 0 || !dp.prompt || !dp.result || dp.id_last < 0) continue;
            auto & info = sinfos[size_t(seq_id)];
            info.last_drafted = 0;

            // Acceptance-adaptive defaulting: after a suspension, skip rounds
            // until the next scheduled probe; a probe that is accepted resumes
            // drafting, one that is not doubles the backoff.
            if (!common_speculative_gate::gate_before_draft(info.suspended, info.probe_rounds,
                    info.probe_backoff, info.n_probe)) {
                continue;
            }

            if (info.corpus.size() < 2 || info.states.size() <= 1) continue;

            const size_t qmax = std::min<size_t>(dp.prompt->size() + 1, 24);
            llama_tokens qtail;
            qtail.reserve(qmax);
            const size_t from_prompt = qmax - 1;
            if (from_prompt > 0) {
                qtail.insert(qtail.end(), dp.prompt->end() - from_prompt, dp.prompt->end());
            }
            qtail.push_back(dp.id_last);

            const int32_t horizon_cap = dp.n_max > 0 ? std::min(dp.n_max, params.n_max) : params.n_max;
            int32_t adaptive_cap = info.ema_accept < 0.2 ? std::max<int32_t>(2, horizon_cap / 2) : horizon_cap;
            // A probe is one cheap round: it only has to show that the content
            // repeats again, so it drafts at most 2 tokens.
            if (info.suspended) adaptive_cap = std::min<int32_t>(adaptive_cap, 2);
            if (adaptive_cap <= 0) continue;

            const size_t min_m = size_t(std::max<int32_t>(1, params.min_match));

            // Longest suffix of qtail that occurs in the corpus.
            int32_t state = 0;
            size_t  matched = 0;
            int32_t best_state = -1;
            for (llama_token token : qtail) {
                for (;;) {
                    const int32_t target = info.find_trans(state, token);
                    if (target >= 0) {
                        state = target;
                        ++matched;
                        break;
                    }
                    if (state == 0) {
                        matched = 0;
                        break;
                    }
                    state = info.states[size_t(state)].link;
                    matched = size_t(info.states[size_t(state)].len);
                }
                if (matched >= min_m) {
                    best_state = state;
                }
            }
            if (best_state < 0) continue;

            // Prefer the most recent occurrence among the deepest few suffix
            // states: last_end is stored per state on creation, so a deeper
            // state can be older than a shorter suffix state.
            int32_t chosen_end = -1;
            int32_t s = best_state;
            for (int steps = 0; s >= 0 && steps < 8; s = info.states[size_t(s)].link, ++steps) {
                if (size_t(info.states[size_t(s)].len) < min_m) break;
                const int32_t end = info.states[size_t(s)].last_end;
                if (end >= 0 && size_t(end) + 1 < info.corpus.size()) {
                    if (chosen_end < 0 || end > chosen_end) {
                        chosen_end = end;
                    }
                }
            }
            if (chosen_end < 0) continue;

            const size_t pos = size_t(chosen_end) + 1;
            const size_t take = std::min<size_t>(size_t(adaptive_cap), info.corpus.size() - pos);
            if (take == 0) continue;
            dp.result->assign(info.corpus.begin() + ptrdiff_t(pos), info.corpus.begin() + ptrdiff_t(pos + take));
            info.last_drafted = uint32_t(take);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (seq_id < 0 || size_t(seq_id) >= sinfos.size()) return;
        auto & info = sinfos[size_t(seq_id)];
        if (!is_other) {
            const double ema_before = info.ema_accept;
            // The gate sees every verify round, including unproductive ones.
            common_speculative_gate::gate_after_accept(info.suspended, info.probe_rounds, info.probe_backoff,
                    info.ema_accept, info.resume_streak, info.rounds,
                    info.win_drafted, info.win_accepted, info.n_suspend, n_accepted, info.last_drafted);
            SPC_DBG("sssd accept seq=%d n_acc=%u last=%u ema %.3f -> %.3f win=%llu/%llu rounds=%u suspended=%d\n",
                    int(seq_id), unsigned(n_accepted), unsigned(info.last_drafted), ema_before, info.ema_accept,
                    (unsigned long long) info.win_drafted, (unsigned long long) info.win_accepted,
                    info.rounds, int(info.suspended));
        }
        info.last_drafted = 0;
    }

    common_speculative_gate::gate_stats gate_stats(llama_seq_id seq_id) const override {
        common_speculative_gate::gate_stats out;
        if (seq_id < 0 || size_t(seq_id) >= sinfos.size()) return out;
        const auto & info = sinfos[size_t(seq_id)];
        out.n_suspend     = info.n_suspend;
        out.n_probe       = info.n_probe;
        out.win_drafted   = info.win_drafted;
        out.win_accepted  = info.win_accepted;
        out.probe_backoff = info.probe_backoff;
        out.probe_rounds  = info.probe_rounds;
        out.resume_streak = info.resume_streak;
        out.rounds        = info.rounds;
        out.ema_accept    = info.ema_accept;
        out.suspended     = info.suspended;
        return out;
    }
};

// Goose context-matched drafting: an adjacency table over the prompt and the
// generated tokens proposes the most frequent continuation chain (the spine).
// The target verifies every proposed token as usual.
struct common_speculative_impl_goose : public common_speculative_impl {
    common_params_speculative_goose params;

    struct seq_info {
        goose::adjacency_table table;
        std::vector<int32_t>   observed;
        seq_info() : table() {}
    };
    std::vector<seq_info> sinfos;

    common_speculative_impl_goose(const common_params_speculative & p, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_GOOSE, n_seq, p.goose.n_max)
        , params(p.goose)
        , sinfos(n_seq) {
        for (auto & info : sinfos) {
            info.table = goose::adjacency_table(params.max_entries, params.order);
        }
        SPC_TRC("adding speculative implementation 'goose' (order=%zu, n_max=%d)\n",
                this->params.order, this->params.n_max);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id < 0 || size_t(seq_id) >= sinfos.size()) return;
        auto & info = sinfos[size_t(seq_id)];
        info.table = goose::adjacency_table(params.max_entries, params.order);
        info.observed.clear();
        const std::vector<int32_t> tokens(prompt.begin(), prompt.end());
        info.table.observe(tokens);
        info.observed = tokens;
    }

    bool process(const common_batch &) override {
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting || !dp.prompt || dp.result == nullptr) {
                continue;
            }
            auto & info = sinfos[size_t(seq_id)];
            const std::vector<int32_t> prompt(dp.prompt->begin(), dp.prompt->end());
            if (prompt.size() > info.observed.size()) {
                // Observe only the new tail (plus one order of overlap so the
                // boundary transition is not lost).
                const size_t from = info.observed.size() > params.order
                        ? info.observed.size() - params.order : 0;
                if (from <= prompt.size()) {
                    const std::vector<int32_t> slice(prompt.begin() + ptrdiff_t(from), prompt.end());
                    info.table.observe(slice);
                }
                info.observed = prompt;
            }
            const auto spine = info.table.spine(prompt, size_t(std::max(1, params.n_max)));
            dp.result->assign(spine.begin(), spine.end());
        }
    }

    void accept(llama_seq_id, uint16_t, bool) override {}
};

// 1228 - bit-plane self-draft. The previous decode's hidden state (before the
// output projection) is scored against the Q8_0 output rows over a bounded
// candidate set; the best candidate is proposed and the ordinary target
// verifier decides what is accepted.
struct common_speculative_impl_bitplane : public common_speculative_impl {
    common_params_speculative_bitplane params;
    llama_context * ctx_tgt = nullptr;
    const llama_model * model_tgt = nullptr;
    size_t n_vocab  = 0;
    size_t n_embd   = 0; // width of one output row
    size_t n_hidden = 0; // width of the hidden state the context returns
    size_t row_bytes = 0; // bytes of one Q8_0 output row
    server_bitplane::draft_accounting accounting; // drafts vs tokens, never mixed

    common_speculative_impl_bitplane(const common_params_speculative & in, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_BITPLANE, n_seq, in.bitplane.n_max)
        , params(in.bitplane)
        , ctx_tgt(in.draft.ctx_tgt) {
        if (!ctx_tgt) {
            throw std::runtime_error("bitplane requires the target context");
        }
        model_tgt = llama_get_model(ctx_tgt);
        n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model_tgt));
        const auto view = llama_model_get_tensor_view(model_tgt, "output.weight");
        // The row width is the tensor's own input width (the output-embedding
        // width), not llama_model_n_embd: derive it from the tensor bytes.
        row_bytes = n_vocab > 0 ? view.nbytes / n_vocab : 0;
        if (view.type != 8 /* Q8_0 */ || n_vocab == 0 || row_bytes == 0 || row_bytes % 34 != 0) {
            throw std::runtime_error("bitplane requires a Q8_0 output.weight tensor");
        }
        n_embd = (row_bytes / 34) * 32;
        n_hidden = llama_model_n_embd(model_tgt);
        if (n_hidden != n_embd) {
            // Never copy a hidden row of one width into a draft of another.
            LOG_WRN("%s: hidden width %zu differs from output row width %zu; the bitplane draft will not run\n",
                    __func__, n_hidden, n_embd);
        }
        // The draft reads the hidden state before the output projection.
        llama_set_embeddings_nextn(ctx_tgt, true, false);
        SPC_TRC("adding speculative implementation 'bitplane' (n_max=%d, top_k=%d, bits=%d)\n",
                this->n_max, this->params.top_k, this->params.bits);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {}

    bool process(const common_batch & /*batch*/) override { return true; }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting || !dp.result || dp.n_max == 0) {
                continue;
            }
            const float * hidden = llama_get_embeddings_nextn_ith(ctx_tgt, 0);
            const float * logits = llama_get_logits_ith(ctx_tgt, -1);
            // Refuse rather than copy a hidden row whose width does not match
            // the output row width (the selector also refuses a mismatch).
            if (!hidden || !logits || n_hidden != n_embd) {
                continue;
            }
            const std::vector<float> hidden_vec(hidden, hidden + n_hidden);
            const auto candidates = server_bitplane::bitplane_top_candidates(logits, n_vocab,
                    size_t(std::max(1, params.top_k)));
            // The output tensor may be device-resident: copy exactly one Q8_0
            // row to the host for each candidate, never more than the row.
            std::vector<uint8_t> host_rows(candidates.size() * row_bytes);
            bool complete = true;
            for (size_t i = 0; i < candidates.size(); ++i) {
                if (llama_model_copy_tensor_row(model_tgt, "output.weight", size_t(candidates[i]),
                        host_rows.data() + i * row_bytes, row_bytes) != row_bytes) {
                    complete = false;
                    break;
                }
            }
            if (!complete) {
                continue;
            }
            // Propose up to the configured tokens per step; the target verifier
            // decides how many survive.
            const size_t limit = size_t(std::max(1, std::min(params.n_max,
                    dp.n_max > 0 ? dp.n_max : params.n_max)));
            const auto chain = server_bitplane::bitplane_propose_chain(hidden_vec, host_rows.data(),
                    candidates.size(), n_embd, limit, 32, params.bits,
                    size_t(std::max(0, params.exact_blocks)), params.normalize);
            for (const uint32_t index : chain) {
                if (index >= candidates.size()) break;
                dp.result->push_back(candidates[index]);
            }
            if (!chain.empty()) {
                // One draft, many proposed tokens: the units stay separate.
                accounting.propose(chain.size());
                ++n_gen_drafts;
                n_gen_tokens += chain.size();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t n_accepted, bool /*is_other*/) override {
        ++n_call_accept;
        accounting.accept(n_accepted);
        if (n_accepted == 0) {
            return;
        }
        ++n_acc_drafts;
        n_acc_tokens += n_accepted;
        if (n_acc_tokens_per_pos.size() < n_accepted) {
            n_acc_tokens_per_pos.resize(n_accepted, 0);
        }
        for (uint16_t i = 0; i < n_accepted; ++i) {
            ++n_acc_tokens_per_pos[i];
        }
    }
};

struct common_speculative_impl_jacobi : public common_speculative_impl {
    common_params_speculative_jacobi params;
    llama_context * ctx_tgt = nullptr;

    struct seq_info {
        std::map<std::vector<int32_t>, std::vector<int32_t>> pool;
        std::vector<int32_t> history;
        uint32_t last_drafted = 0;
        bool refined = false;
    };

    struct state_wire {
        uint32_t magic;
        uint32_t version;
        uint32_t pool_entries;
    };
    static constexpr uint32_t state_magic   = 0x4A434231u; // "JCB1"
    static constexpr uint32_t state_version = 1;

    std::vector<seq_info> sinfos;

    common_speculative_impl_jacobi(const common_params_speculative & p, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_JACOBI, n_seq, p.jacobi.n_max)
        , params(p.jacobi)
        , sinfos(n_seq) {
        SPC_TRC("adding speculative implementation 'jacobi' (window=%u, iters=%u, n_max=%d)\n",
                this->params.window, this->params.max_iters, this->params.n_max);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (seq_id < 0 || size_t(seq_id) >= sinfos.size()) return false;
        const auto & info = sinfos[size_t(seq_id)];
        const state_wire w { state_magic, state_version, uint32_t(std::min<size_t>(info.pool.size(), UINT32_MAX)) };
        data.resize(sizeof(w));
        std::memcpy(data.data(), &w, sizeof(w));
        return true;
    }

    bool validate_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) const override {
        if (seq_id < 0 || size_t(seq_id) >= sinfos.size()) return false;
        if (data.empty()) return true;
        if (data.size() != sizeof(state_wire)) return false;
        state_wire w {};
        std::memcpy(&w, data.data(), sizeof(w));
        return w.magic == state_magic && w.version == state_version;
    }

    bool set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (!validate_state(seq_id, data)) return false;
        auto & info = sinfos[size_t(seq_id)];
        if (data.empty()) {
            info.pool.clear();
            info.history.clear();
        }
        info.last_drafted = 0;
        return true;
    }

    void harvest_sequence(seq_info & info, const std::vector<int32_t> & seq) const {
        const size_t min_k = std::max<size_t>(1, params.min_match);
        const size_t max_k = std::max(min_k, params.ngram_len);
        const size_t max_cont = size_t(std::max<int32_t>(1, params.n_max));
        for (size_t k = min_k; k <= max_k; ++k) {
            if (seq.size() <= k) break;
            for (size_t i = 0; i + k < seq.size(); ++i) {
                std::vector<int32_t> key(seq.begin() + ptrdiff_t(i), seq.begin() + ptrdiff_t(i + k));
                const size_t rem = std::min(seq.size() - (i + k), max_cont);
                std::vector<int32_t> cont(seq.begin() + ptrdiff_t(i + k), seq.begin() + ptrdiff_t(i + k + rem));
                if (info.pool.size() < params.max_pool || info.pool.count(key) != 0) {
                    info.pool[std::move(key)] = std::move(cont);
                }
            }
        }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id < 0 || size_t(seq_id) >= sinfos.size()) return;
        auto & info = sinfos[size_t(seq_id)];
        info.pool.clear();
        info.history.clear();
        info.last_drafted = 0;
        info.refined = false;
        if (prompt.empty()) return;

        const size_t tail_keep = std::min<size_t>(prompt.size(), 512);
        info.history.assign(prompt.end() - ptrdiff_t(tail_keep), prompt.end());
        harvest_sequence(info, info.history);
    }

    bool process(const common_batch & batch) override {
        for (const auto & tok : batch.tokens) {
            const llama_seq_id sid = tok.seq_id;
            if (sid < 0 || size_t(sid) >= sinfos.size() || tok.id == LLAMA_TOKEN_NULL) continue;
            auto & info = sinfos[size_t(sid)];
            info.history.push_back(tok.id);
            if (info.history.size() > 2048) {
                info.history.erase(info.history.begin(), info.history.begin() + 512);
            }
            const size_t min_k = std::max<size_t>(1, params.min_match);
            const size_t max_k = std::max(min_k, params.ngram_len);
            const size_t max_cont = size_t(std::max<int32_t>(1, params.n_max));
            for (size_t k = min_k; k <= max_k; ++k) {
                if (info.history.size() <= k + 1) continue;
                const size_t start_max = info.history.size() - k - 1;
                const size_t start_min = start_max >= max_cont ? start_max - max_cont + 1 : 0;
                for (size_t s = start_min; s <= start_max; ++s) {
                    std::vector<int32_t> key(info.history.begin() + ptrdiff_t(s), info.history.begin() + ptrdiff_t(s + k));
                    const size_t rem = std::min(info.history.size() - (s + k), max_cont);
                    std::vector<int32_t> cont(info.history.begin() + ptrdiff_t(s + k), info.history.begin() + ptrdiff_t(s + k + rem));
                    if (info.pool.size() < params.max_pool || info.pool.count(key) != 0) {
                        info.pool[std::move(key)] = std::move(cont);
                    }
                }
            }
        }
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        for (llama_seq_id seq_id = 0; seq_id < llama_seq_id(n_seq); ++seq_id) {
            auto & dp = dparams[size_t(seq_id)];
            if (!dp.drafting || dp.n_max == 0 || !dp.prompt || !dp.result || dp.id_last < 0) continue;
            auto & info = sinfos[size_t(seq_id)];
            info.last_drafted = 0;
            if (!info.refined && ctx_tgt != nullptr) {
                info.refined = true;
                const llama_pos kv_max = llama_memory_seq_pos_max_any(llama_get_memory(ctx_tgt), seq_id);
                const llama_pos start_pos = dp.pos0 > 0 ? dp.pos0 : (kv_max >= 0 ? kv_max + 1 : 0);
                const llama_pos n_ctx = (llama_pos) llama_n_ctx(ctx_tgt);
                uint32_t eff_window = std::min<uint32_t>(params.window, std::max<uint32_t>(2, uint32_t(llama_n_ubatch(ctx_tgt))));
                eff_window = std::min<uint32_t>(eff_window, std::max<uint32_t>(2, uint32_t(std::max<int32_t>(1, params.n_max)) + 1));
                // The lookahead decodes scratch rows on the live target context and
                // rolls them back. The rollback restores the PARTIAL_ONLY checkpoint
                // (recurrent cells) and then removes the attention suffix; it was
                // measured exact on hybrid memories with q8_0 KV and FlashAttention
                // after the seq_pos_max early-out was removed from the rollback
                // (test-hybrid-restore-fidelity). A refused rollback is reported by
                // jacobi_lookahead::run and disables the result, so no configuration
                // gate is needed here anymore.
                if (const char * tr = std::getenv("LLAMA_SPEC_TRACE")) {
                    if (tr[0] != '\0' && std::strcmp(tr, "0") != 0) {
                        const bool arbitrary_ranges =
                                llama_memory_get_seq_rm_capability(llama_get_memory(ctx_tgt)).arbitrary_ranges;
                        std::fprintf(stderr, "SPECTRACE jacobi-lookahead-gate start_pos=%d kv_max=%d window=%u arbitrary_ranges=%d\n",
                                start_pos, kv_max, eff_window, (int) arbitrary_ranges);
                        std::fflush(stderr);
                    }
                }
                if (start_pos > 0 && kv_max == start_pos - 1 && eff_window >= 2 &&
                        start_pos + (llama_pos) eff_window <= n_ctx) {
                    jacobi_lookahead::config jcfg;
                    jcfg.window    = eff_window;
                    jcfg.max_iters = params.max_iters;
                    jcfg.ngram_len = params.ngram_len;
                    jcfg.max_pool  = params.max_pool;
                    const auto jres = jacobi_lookahead::run(ctx_tgt, seq_id, start_pos, dp.id_last, jcfg);
                    if (const char * tr = std::getenv("LLAMA_SPEC_TRACE")) {
                        if (tr[0] != '\0' && std::strcmp(tr, "0") != 0) {
                            std::fprintf(stderr, "SPECTRACE jacobi-lookahead start_pos=%d window=%u iters=%u ran=%d converged=%d pool=%u error=%s fixed=",
                                    start_pos, jcfg.window, jres.iterations, (int) jres.ran, (int) jres.converged,
                                    jres.ngrams_collected, jres.error.empty() ? "-" : jres.error.c_str());
                            for (size_t fi = 0; fi < jres.fixed_point.size(); ++fi) {
                                std::fprintf(stderr, "%s%d", fi ? "," : "", jres.fixed_point[fi]);
                            }
                            std::fprintf(stderr, "\n");
                            std::fflush(stderr);
                        }
                    }
                    if (jres.ran) {
                        for (const auto & kv : jres.pool) {
                            if (info.pool.size() < params.max_pool || info.pool.count(kv.first) != 0) {
                                info.pool[kv.first] = kv.second;
                            }
                        }
                        if (!jres.fixed_point.empty()) {
                            std::vector<int32_t> joined;
                            const size_t p_tail = std::min<size_t>(dp.prompt->size(), params.ngram_len);
                            if (p_tail > 0) {
                                joined.insert(joined.end(), dp.prompt->end() - ptrdiff_t(p_tail), dp.prompt->end());
                            }
                            joined.insert(joined.end(), jres.fixed_point.begin(), jres.fixed_point.end());
                            harvest_sequence(info, joined);
                        }
                    }
                }
            }
            if (info.pool.empty()) continue;

            const size_t max_k = std::max<size_t>(1, params.ngram_len);
            const size_t min_k = std::min(max_k, std::max<size_t>(1, params.min_match));
            std::vector<int32_t> qtail;
            const size_t from_prompt = std::min<size_t>(dp.prompt->size(), max_k > 0 ? max_k - 1 : 0);
            if (from_prompt > 0) {
                qtail.insert(qtail.end(), dp.prompt->end() - ptrdiff_t(from_prompt), dp.prompt->end());
            }
            qtail.push_back(dp.id_last);

            const int32_t cap = dp.n_max > 0 ? std::min(dp.n_max, params.n_max) : params.n_max;
            if (cap <= 0) continue;

            for (size_t mlen = std::min(qtail.size(), max_k); mlen >= min_k; --mlen) {
                std::vector<int32_t> key(qtail.end() - ptrdiff_t(mlen), qtail.end());
                auto it = info.pool.find(key);
                if (it != info.pool.end() && !it->second.empty()) {
                    const size_t take = std::min<size_t>(size_t(cap), it->second.size());
                    dp.result->assign(it->second.begin(), it->second.begin() + ptrdiff_t(take));
                    // 1136 - NanoSpec: the drafter consumes the active
                    // vocabulary, so only those tokens are proposed. The
                    // verification path is untouched and still scores the
                    // full vocabulary.
                    if (dp.active_vocab != nullptr && !dp.active_vocab->empty()) {
                        const auto & allowed = *dp.active_vocab;
                        const size_t before = dp.result->size();
                        dp.result->erase(std::remove_if(dp.result->begin(), dp.result->end(),
                                [&](int32_t token) {
                                    return std::find(allowed.begin(), allowed.end(), token) == allowed.end();
                                }), dp.result->end());
                        if (const char * tr = std::getenv("LLAMA_SPEC_TRACE")) {
                            if (tr[0] != '\0' && std::strcmp(tr, "0") != 0) {
                                std::fprintf(stderr, "SPECTRACE jacobi-draft pool=%zu mlen=%zu active_vocab=%zu before=%zu after=%zu\n",
                                        info.pool.size(), mlen, allowed.size(), before, dp.result->size());
                                std::fflush(stderr);
                            }
                        }
                    } else if (const char * tr = std::getenv("LLAMA_SPEC_TRACE")) {
                        if (tr[0] != '\0' && std::strcmp(tr, "0") != 0) {
                            std::fprintf(stderr, "SPECTRACE jacobi-draft pool=%zu mlen=%zu active_vocab=0 before=%zu after=%zu\n",
                                    info.pool.size(), mlen, dp.result->size(), dp.result->size());
                            std::fflush(stderr);
                        }
                    }
                    info.last_drafted = uint32_t(dp.result->size());
                    break;
                }
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        if (seq_id < 0 || size_t(seq_id) >= sinfos.size()) return;
        sinfos[size_t(seq_id)].last_drafted = 0;
    }
};

struct common_speculative_impl_knapspec : public common_speculative_impl {
    common_params_speculative_knapspec params;
    llama_context * ctx_tgt = nullptr;

    struct seq_info {
        bool      calibrated         = false;
        llama_pos last_calib_depth   = -1;
        size_t    draft_calls        = 0;
        size_t    draft_tokens       = 0;
        double    total_draft_ms     = 0.0;
        knapspec::knapspec_plan plan;
        std::vector<knapspec::depth_sample> history;
    };

    struct state_wire {
        uint32_t  magic;
        uint32_t  version;
        uint32_t  kept_attn_count;
        uint32_t  kept_mlp_count;
        llama_pos calib_depth;
    };
    static constexpr uint32_t state_magic   = 0x4B4E5031u; // "KNP1"
    static constexpr uint32_t state_version = 1;

    std::vector<seq_info> sinfos;

    common_speculative_impl_knapspec(const common_params_speculative & p, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_KNAPSPEC, n_seq, p.knapspec.n_max)
        , params(p.knapspec)
        , sinfos(n_seq) {
        SPC_TRC("adding speculative implementation 'knapspec' (n_max=%d, budget_ratio=%.2f)\n",
                this->params.n_max, this->params.budget_ratio);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (seq_id < 0 || size_t(seq_id) >= sinfos.size()) return false;
        const auto & info = sinfos[size_t(seq_id)];
        const state_wire w {
            state_magic, state_version,
            info.plan.kept_attn_count, info.plan.kept_mlp_count,
            info.last_calib_depth
        };
        data.resize(sizeof(w));
        std::memcpy(data.data(), &w, sizeof(w));
        return true;
    }

    bool validate_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) const override {
        if (seq_id < 0 || size_t(seq_id) >= sinfos.size()) return false;
        if (data.empty()) return true;
        if (data.size() != sizeof(state_wire)) return false;
        state_wire w {};
        std::memcpy(&w, data.data(), sizeof(w));
        return w.magic == state_magic && w.version == state_version;
    }

    bool set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (!validate_state(seq_id, data)) return false;
        auto & info = sinfos[size_t(seq_id)];
        info.calibrated = false;
        info.last_calib_depth = -1;
        info.plan = {};
        return true;
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        if (seq_id < 0 || size_t(seq_id) >= sinfos.size()) return;
        auto & info = sinfos[size_t(seq_id)];
        info.calibrated = false;
        info.last_calib_depth = -1;
        info.plan = {};
        info.history.clear();
        info.draft_calls = 0;
        info.draft_tokens = 0;
        info.total_draft_ms = 0.0;
    }

    bool process(const common_batch & /*batch*/) override {
        return true;
    }

    bool calibrate_seq(llama_seq_id seq_id, llama_pos start_pos, llama_token anchor_token) {
        if (seq_id < 0 || size_t(seq_id) >= sinfos.size() || !ctx_tgt || anchor_token < 0) {
            return false;
        }
        auto & info = sinfos[size_t(seq_id)];
        knapspec::depth_sample sample;
        std::string err;
        if (!knapspec::measure_depth_profile(ctx_tgt, seq_id, start_pos, anchor_token, sample, &err)) {
            SPC_WRN("knapspec calibration failed at pos=%d: %s\n", (int) start_pos, err.c_str());
            return false;
        }
        info.plan = knapspec::solve_decoupled_knapsack(llama_get_model(ctx_tgt), sample, params.budget_ratio);
        if (!info.plan.valid) {
            return false;
        }
        info.calibrated = true;
        info.last_calib_depth = start_pos;
        if (info.history.size() < 64) {
            info.history.push_back(sample);
        } else {
            info.history.erase(info.history.begin());
            info.history.push_back(sample);
        }
        SPC_INF("knapspec calibrated depth=%d full=%.3fms attn=%.3fms recr=%.3fms mlp=%.3fms kept_attn=%u/%u kept_mlp=%u/%u pred_draft=%.3fms\n",
                (int) sample.kv_depth, sample.full_pass_ms, sample.full_attn_ms_per_layer,
                sample.recr_ms_per_layer, sample.mlp_ms_per_layer,
                info.plan.kept_attn_count, info.plan.total_attn_count,
                info.plan.kept_mlp_count, info.plan.total_mlp_count,
                info.plan.predicted_draft_ms);
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        for (llama_seq_id seq_id = 0; seq_id < llama_seq_id(n_seq); ++seq_id) {
            auto & dp = dparams[size_t(seq_id)];
            if (!dp.drafting || dp.n_max == 0 || !dp.prompt || !dp.result || dp.id_last < 0 || !ctx_tgt) {
                continue;
            }
            auto & info = sinfos[size_t(seq_id)];
            auto * mem = llama_get_memory(ctx_tgt);
            if (!mem) {
                continue;
            }
            const llama_pos kv_max = llama_memory_seq_pos_max_any(mem, seq_id);
            const llama_pos start_pos = dp.pos0 > 0 ? dp.pos0 : (kv_max >= 0 ? kv_max + 1 : 0);
            if (start_pos <= 0 || kv_max != start_pos - 1) {
                continue;
            }
            const int32_t cap = dp.n_max > 0 ? std::min(dp.n_max, params.n_max) : params.n_max;
            if (cap <= 0 || start_pos + cap >= llama_pos(llama_n_ctx(ctx_tgt))) {
                continue;
            }

            const bool need_recalib = !info.calibrated || !info.plan.valid ||
                    start_pos < info.last_calib_depth ||
                    uint32_t(start_pos - info.last_calib_depth) >= params.recalibrate_delta;
            if (need_recalib && !calibrate_seq(seq_id, start_pos, dp.id_last)) {
                continue;
            }

            knapspec::draft_stats stats;
            auto drafted = knapspec::draft(ctx_tgt, seq_id, start_pos, dp.id_last, info.plan, cap, &stats);
            if (!drafted.empty()) {
                *dp.result = std::move(drafted);
                info.draft_calls++;
                info.draft_tokens += dp.result->size();
                info.total_draft_ms += stats.draft_elapsed_ms;
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {}
};

namespace {

class common_speculative_replay_vector_provider final : public common_speculative_replay_provider {
public:
    common_speculative_replay_vector_provider(std::shared_ptr<const llama_tokens> tokens,
            std::string scope_key, uint32_t vocab)
        : tokens_(std::move(tokens)), scope_key_(std::move(scope_key)), vocab_(vocab) {}

    const std::string & scope_key() const noexcept override { return scope_key_; }
    uint32_t n_vocab() const noexcept override { return vocab_; }

    common_speculative_replay_status draft_after(size_t index, llama_token current,
            size_t max_tokens, llama_tokens & out, std::string & error) const override {
        out.clear();
        error.clear();
        if (!tokens_ || index >= tokens_->size()) return common_speculative_replay_status::exhausted;
        if (current < 0 || uint32_t(current) >= vocab_ || (*tokens_)[index] != current) {
            return common_speculative_replay_status::no_match;
        }
        if (max_tokens == 0 || index + 1 >= tokens_->size()) return common_speculative_replay_status::exhausted;
        const size_t first = index + 1;
        const size_t count = std::min(max_tokens, tokens_->size() - first);
        out.assign(tokens_->begin() + first, tokens_->begin() + first + count);
        return common_speculative_replay_status::match;
    }

private:
    std::shared_ptr<const llama_tokens> tokens_;
    std::string scope_key_;
    uint32_t vocab_;
};

} // namespace

struct common_speculative {
    common_speculative_draft_params_vec dparams;

    // list of implementations to use and their states
    std::vector<std::unique_ptr<common_speculative_impl>> impls;

    // which implementaion was used for a given seq_id
    std::vector<common_speculative_impl *> impl_last;

    std::vector<double> synth_probs;
};

bool common_speculative_ngram_cache_set_archive_source(
        common_speculative * spec, llama_seq_id seq_id, const std::string & scope_key,
        const std::vector<llama_token> & seed_tokens) {
    return common_speculative_ngram_cache_set_archive_sources(
            spec, seq_id, scope_key, std::vector<llama_tokens>{seed_tokens});
}

bool common_speculative_ngram_cache_set_archive_sources(
        common_speculative * spec, llama_seq_id seq_id, const std::string & scope_key,
        const std::vector<llama_tokens> & source_sequences) {
    constexpr size_t max_scope_key_bytes = 128;
    constexpr size_t max_archive_sources = 16;
    constexpr size_t max_archive_tokens_per_seq = 8192;
    constexpr size_t max_archive_tokens_all_seqs = 32768;
    if (!spec || scope_key.empty() || scope_key.size() > max_scope_key_bytes ||
            source_sequences.size() > max_archive_sources) {
        return false;
    }
    for (auto & impl : spec->impls) {
        if (impl->type != COMMON_SPECULATIVE_TYPE_NGRAM_CACHE) continue;
        auto * ngram = static_cast<common_speculative_impl_ngram_cache *>(impl.get());
        if (seq_id < 0 || static_cast<size_t>(seq_id) >= ngram->sinfos.size()) return false;
        auto & sinfo = ngram->sinfos[seq_id];
        if (source_sequences.empty()) {
            sinfo.ngram_cache_archive.clear();
            sinfo.ngram_cache_archive_scope.clear();
            sinfo.ngram_cache_archive_tokens = 0;
            return true;
        }

        common_ngram_cache archive_cache;
        size_t archive_tokens = 0;
        for (const auto & source : source_sequences) {
            if (source.size() < 2) continue;
            if (source.size() > max_archive_tokens_per_seq ||
                    source.size() > max_archive_tokens_per_seq - archive_tokens ||
                    std::any_of(source.begin(), source.end(), [](llama_token token) { return token < 0; })) {
                return false;
            }
            archive_tokens += source.size();
            std::vector<llama_token> bounded_source(source);
            common_ngram_cache_update(archive_cache, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                    bounded_source, static_cast<int>(bounded_source.size()), false);
        }
        if (archive_cache.empty() || archive_tokens > max_archive_tokens_per_seq) return false;

        size_t other_seq_tokens = 0;
        for (size_t i = 0; i < ngram->sinfos.size(); ++i) {
            if (i == static_cast<size_t>(seq_id)) continue;
            other_seq_tokens += ngram->sinfos[i].ngram_cache_archive_tokens;
        }
        if (other_seq_tokens > max_archive_tokens_all_seqs ||
                archive_tokens > max_archive_tokens_all_seqs - other_seq_tokens) {
            return false;
        }
        sinfo.ngram_cache_archive = std::move(archive_cache);
        sinfo.ngram_cache_archive_scope = scope_key;
        sinfo.ngram_cache_archive_tokens = archive_tokens;
        return true;
    }
    return false;
}

bool common_speculative_archive_suffix_set_sources(common_speculative * spec,
        llama_seq_id seq_id, const std::string & scope_key,
        const std::vector<llama_tokens> & sources) {
    if (!spec) return false;
    for (auto & impl : spec->impls) {
        if (impl->type != COMMON_SPECULATIVE_TYPE_ARCHIVE_SUFFIX) continue;
        auto & suffix = static_cast<common_speculative_impl_archive_suffix &>(*impl);
        if (seq_id < 0 || size_t(seq_id) >= suffix.sinfos.size()) return false;
        suffix.clear(seq_id); // failed replacement must revoke the old corpus
        if (scope_key.empty() || scope_key.size() > 128) return false;
        if (sources.empty()) return true;
        auto & info = suffix.sinfos[size_t(seq_id)];
        try {
            if (!info.index.build(sources, suffix.params.max_resident_bytes)) return false;
            info.scope = scope_key;
            return true;
        } catch (...) {
            suffix.clear(seq_id);
            return false;
        }
    }
    return false;
}

void common_speculative_archive_suffix_clear_sources(common_speculative * spec, llama_seq_id seq_id) {
    if (!spec) return;
    for (auto & impl : spec->impls) {
        if (impl->type != COMMON_SPECULATIVE_TYPE_ARCHIVE_SUFFIX) continue;
        auto & suffix = static_cast<common_speculative_impl_archive_suffix &>(*impl);
        if (seq_id >= 0 && size_t(seq_id) < suffix.sinfos.size()) suffix.clear(seq_id);
    }
}

bool common_speculative_archive_suffix_set_provider(common_speculative * spec, llama_seq_id seq_id,
        const std::string & expected_scope_key, uint32_t n_vocab,
        std::shared_ptr<const common_archive_suffix_provider> provider) {
    if (!spec) return false;
    for (auto & impl : spec->impls) {
        if (impl->type != COMMON_SPECULATIVE_TYPE_ARCHIVE_SUFFIX) continue;
        auto & suffix = static_cast<common_speculative_impl_archive_suffix &>(*impl);
        if (seq_id < 0 || size_t(seq_id) >= suffix.sinfos.size()) return false;
        // A replacement attempt always revokes the old provider first.
        suffix.clear(seq_id);
        auto & info = suffix.sinfos[size_t(seq_id)];
        if (!info.epochs_valid) return false;
        if (!provider || expected_scope_key.empty() || expected_scope_key.size() > 128 || !n_vocab ||
                provider->scope_key() != expected_scope_key) return false;
        info.scope = expected_scope_key;
        info.n_vocab = n_vocab;
        info.provider = std::move(provider);
        return true;
    }
    return false;
}

void common_speculative_archive_suffix_clear_provider(common_speculative * spec, llama_seq_id seq_id) {
    if (!spec) return;
    for (auto & impl : spec->impls) {
        if (impl->type != COMMON_SPECULATIVE_TYPE_ARCHIVE_SUFFIX) continue;
        auto & suffix = static_cast<common_speculative_impl_archive_suffix &>(*impl);
        if (seq_id >= 0 && size_t(seq_id) < suffix.sinfos.size()) suffix.clear(seq_id);
    }
}

bool common_speculative_replay_set_provider(common_speculative * spec, llama_seq_id seq_id,
        const std::string & expected_scope_key, uint32_t n_vocab,
        std::shared_ptr<const common_speculative_replay_provider> provider) {
    if (!spec) return false;
    for (auto & impl : spec->impls) {
        if (impl->type != COMMON_SPECULATIVE_TYPE_REPLAY_MEMO) continue;
        auto & replay=static_cast<common_speculative_impl_replay_memo &>(*impl);
        if (seq_id<0 || size_t(seq_id)>=replay.sinfos.size()) return false;
        auto & info=replay.sinfos[size_t(seq_id)];
        replay.revoke(info);
        if (!info.epochs_valid || !provider || expected_scope_key.empty() || expected_scope_key.size()>128 ||
                !n_vocab || provider->scope_key()!=expected_scope_key || provider->n_vocab()!=n_vocab) return false;
        info.provider=std::move(provider); info.scope=expected_scope_key; info.n_vocab=n_vocab;
        return true;
    }
    return false;
}

std::shared_ptr<const common_speculative_replay_provider> common_speculative_replay_make_provider(
        std::shared_ptr<const llama_tokens> tokens,
        const common_speculative_replay_scope & bound_scope) {
    const std::string key=common_speculative_replay_scope_key(bound_scope);
    if (!tokens || tokens->empty() || key.empty() || !bound_scope.n_vocab ||
            std::any_of(tokens->begin(),tokens->end(),[&](llama_token token) {
                return token<0 || uint32_t(token)>=bound_scope.n_vocab;
            })) return {};
    try {
        return std::make_shared<const common_speculative_replay_vector_provider>(
                std::move(tokens),key,bound_scope.n_vocab);
    } catch (...) {
        return {};
    }
}

void common_speculative_replay_clear_provider(common_speculative * spec, llama_seq_id seq_id) {
    if (!spec) return;
    for (auto & impl : spec->impls) {
        if (impl->type != COMMON_SPECULATIVE_TYPE_REPLAY_MEMO) continue;
        auto & replay=static_cast<common_speculative_impl_replay_memo &>(*impl);
        if (seq_id>=0 && size_t(seq_id)<replay.sinfos.size()) replay.revoke(replay.sinfos[size_t(seq_id)]);
    }
}

void common_speculative_ngram_cache_clear_archive_source(common_speculative * spec, llama_seq_id seq_id) {
    if (!spec) return;
    for (auto & impl : spec->impls) {
        if (impl->type != COMMON_SPECULATIVE_TYPE_NGRAM_CACHE) continue;
        auto * ngram = static_cast<common_speculative_impl_ngram_cache *>(impl.get());
        if (seq_id < 0 || static_cast<size_t>(seq_id) >= ngram->sinfos.size()) return;
        auto & sinfo = ngram->sinfos[seq_id];
        sinfo.ngram_cache_archive.clear();
        sinfo.ngram_cache_archive_scope.clear();
        sinfo.ngram_cache_archive_tokens = 0;
    }
}

static common_ngram_map get_common_ngram_map(
        common_speculative_type type,
        const common_params_speculative_ngram_map & config) {
    uint16_t size_key   = config.size_n;
    uint16_t size_value = config.size_m;
    bool     key_only   = type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K;
    uint16_t min_hits   = config.min_hits;

    return common_ngram_map(size_key, size_value, key_only, min_hits);
}

static std::unique_ptr<common_speculative_impl_ngram_cache> create_state_ngram_cache(
        const common_speculative_config & config,
        uint32_t n_seq) {
    uint16_t n_draft = 8; // TODO get from config?

    return std::make_unique<common_speculative_impl_ngram_cache>(config.params, n_seq, n_draft);
}

std::string common_speculative_type_name_str(const std::vector<common_speculative_type> & types) {
    std::string result;

    for (size_t i = 0; i < types.size(); i++) {
        if (i > 0) {
            result += ",";
        }
        result += common_speculative_type_to_str(types[i]);
    }
    return result;
}

const char * common_speculative_all_types_str() {
    static std::string all_types_str = []() {
        std::vector<common_speculative_type> types;
        types.reserve(COMMON_SPECULATIVE_TYPE_COUNT);
        for (int i = 0; i < COMMON_SPECULATIVE_TYPE_COUNT; i++) {
            types.push_back((common_speculative_type) i);
        }
        return common_speculative_type_name_str(types);
    }();
    return all_types_str.c_str();
}

std::string common_speculative_type_to_str(common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NONE:           return "none";
        case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:   return "draft-simple";
        case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:   return "draft-eagle3";
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:      return "draft-mtp";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:   return "draft-dflash";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:   return "draft-dspark";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:  return "draft-dflash2";
        case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: return "draft-lilicorr";
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:   return "ngram-simple";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:    return "ngram-map-k";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:  return "ngram-map-k4v";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:      return "ngram-mod";
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:    return "ngram-cache";
        case COMMON_SPECULATIVE_TYPE_GRAMMAR_FORCED: return "grammar-forced";
        case COMMON_SPECULATIVE_TYPE_ARCHIVE_SUFFIX: return "archive-suffix";
        case COMMON_SPECULATIVE_TYPE_REPLAY_MEMO: return "replay-memo";
        case COMMON_SPECULATIVE_TYPE_SSSD:           return "sssd";
        case COMMON_SPECULATIVE_TYPE_JACOBI:         return "jacobi";
    case COMMON_SPECULATIVE_TYPE_GOOSE:          return "goose";
        case COMMON_SPECULATIVE_TYPE_KNAPSPEC:       return "knapspec";
        case COMMON_SPECULATIVE_TYPE_BITPLANE:        return "bitplane";
        default:                                     return "unknown";
    }
}

std::vector<common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names) {
    std::vector<common_speculative_type> types;
    types.reserve(names.size());

    for (const auto & name : names) {
        auto type = common_speculative_type_from_name_map.find(name);
        if (type != common_speculative_type_from_name_map.end()) {
            if (type->second == COMMON_SPECULATIVE_TYPE_NONE) {
                return std::vector<common_speculative_type> { COMMON_SPECULATIVE_TYPE_NONE };
            }
            types.push_back(type->second);
            continue;
        }
        throw std::invalid_argument("unknown speculative type: " + name);
    }

    return types;
}

common_speculative_type common_speculative_type_from_name(const std::string & name) {
    const auto it = common_speculative_type_from_name_map.find(name);
    if (it == common_speculative_type_from_name_map.end()) {
        return COMMON_SPECULATIVE_TYPE_COUNT;
    }
    return it->second;
}

std::vector<common_speculative_type> common_speculative_types_from_gguf(const std::string & path) {
    struct gguf_init_params gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };

    gguf_context_ptr gguf_ctx(gguf_init_from_file(path.c_str(), gguf_params));
    if (!gguf_ctx) {
        return {};
    }

    const int64_t arch_id = gguf_find_key(gguf_ctx.get(), "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(gguf_ctx.get(), arch_id) != GGUF_TYPE_STRING) {
        return {};
    }

    const std::string arch = gguf_get_val_str(gguf_ctx.get(), arch_id);
    if (arch != "dflash") {
        const uint32_t block_count = gguf_get_val_u32(gguf_ctx.get(), gguf_find_key(gguf_ctx.get(), (arch + ".block_count").c_str()));

        if (gguf_find_tensor(gguf_ctx.get(), ("blk." + std::to_string(block_count - 1) + ".nextn.eh_proj.weight").c_str()) >= 0) {
            return { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        }

        return {};
    }

    // draft-dflash runs every DFlash family draft, the head of the loaded draft picks the driver
    const auto type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;

    SPC_INF("auto-detected speculative type '%s' from the draft model metadata\n", common_speculative_type_to_str(type).c_str());

    return { type };
}

static uint32_t common_get_enabled_speculative_configs(const std::vector<common_speculative_type> & configs) {
    uint32_t result = 0;
    for (size_t i = 0; i < configs.size(); i++) {
        result |= (1u << configs[i]);
    }
    return result;
}

int32_t common_speculative_n_max(const common_params_speculative * spec) {
    int32_t n_max = 0;

    for (const auto type : spec->types) {
        switch (type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
                n_max = std::max(n_max, std::max(0, spec->draft.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
                n_max = std::max(n_max, (int32_t) spec->ngram_simple.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k4v.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
                n_max = std::max(n_max, std::max(0, spec->ngram_mod.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                n_max = std::max(n_max, (int32_t) 8);
                break;
            case COMMON_SPECULATIVE_TYPE_GRAMMAR_FORCED:
                n_max = std::max(n_max, std::max(0, spec->grammar_forced.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_ARCHIVE_SUFFIX:
                n_max = std::max(n_max, std::max(0, spec->archive_suffix.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_REPLAY_MEMO:
                n_max = std::max(n_max, std::max(0, spec->replay_memo.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_SSSD:
                n_max = std::max(n_max, std::max(0, spec->sssd.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_JACOBI:
                n_max = std::max(n_max, std::max(0, spec->jacobi.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_GOOSE:
                n_max = std::max(n_max, std::max(0, spec->goose.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_KNAPSPEC:
                n_max = std::max(n_max, std::max(0, spec->knapspec.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NONE:
            case COMMON_SPECULATIVE_TYPE_COUNT:
                break;
        }
    }

    return n_max;
}

int32_t common_speculative_n_max(const common_speculative * spec) {
    int32_t n_max = 0;

    if (spec == nullptr) {
        return n_max;
    }

    for (const auto & impl : spec->impls) {
        n_max = std::max(n_max, std::max(0, impl->n_max));
    }

    return n_max;
}

bool common_speculative_dflash_causal_attn(const llama_model * model) {
    GGML_ASSERT(model != nullptr);
    char buf[16] = {};
    return llama_model_meta_val_str(
               model, "dflash.attention.causal", buf, sizeof(buf)) >= 0 &&
           std::strcmp(buf, "true") == 0;
}

bool common_speculative_dflash_adaptive_dm_supported(int32_t selector_top_k) {
    return selector_top_k <= 0;
}

bool common_speculative_dflash_backend_sampling_allowed(
        bool requested, int32_t target_device_count, bool is_dflash2) {
    // DFlash1 borrows the target output projection. Tensor-parallel targets
    // therefore produce vocabulary-axis split logits, which TOP_K cannot
    // consume independently on each shard. DFlash2 uses its selector lattice.
    return requested && target_device_count <= 1 && !is_dflash2;
}

bool common_speculative_adaptive_dm_supported(const common_speculative * spec) {
    if (spec == nullptr) {
        return false;
    }

    for (const auto & impl : spec->impls) {
        if (impl->adaptive_dm_supported()) {
            return true;
        }
    }

    return false;
}

bool common_speculative_draft_memory_is_shared(const common_speculative * spec) {
    if (spec == nullptr) {
        return false;
    }

    for (const auto & impl : spec->impls) {
        if (impl->draft_memory_is_shared()) {
            return true;
        }
    }

    return false;
}

std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max) {
    const bool has_length = spec->synth_len != -1.0;
    const bool has_rates  = !spec->synth_rates.empty();

    if (!has_length && !has_rates) {
        return {};
    }
    if (has_length && has_rates) {
        throw std::invalid_argument("synthetic acceptance length and rates are mutually exclusive");
    }

    if (n_max <= 0) {
        throw std::invalid_argument("synthetic acceptance requires at least one speculative token");
    }

    if (has_rates) {
        const auto & rates = spec->synth_rates;
        if (rates.size() != (size_t) n_max) {
            throw std::invalid_argument(string_format(
                    "synthetic acceptance rates must contain %d values, got %zu", n_max, rates.size()));
        }

        for (size_t i = 0; i < rates.size(); ++i) {
            if (!std::isfinite(rates[i]) || rates[i] < 0.0 || rates[i] > 1.0) {
                throw std::invalid_argument("synthetic acceptance rates must be finite and within [0, 1]");
            }
            if (i > 0 && rates[i] > rates[i - 1]) {
                throw std::invalid_argument("synthetic acceptance rates must be monotonically non-increasing");
            }
        }

        return rates;
    }

    const double length = spec->synth_len;
    const double length_max = (double) n_max + 1.0;
    if (!std::isfinite(length) || length < 1.0 || length > length_max) {
        throw std::invalid_argument(string_format(
                "synthetic acceptance length must be finite and within [1, %.0f]", length_max));
    }

    double p = 0.0;
    if (length == length_max) {
        p = 1.0;
    } else if (length > 1.0) {
        double p_min = 0.0;
        double p_max = 1.0;
        for (int i = 0; i < 32; ++i) {
            const double p_mid = 0.5 * (p_min + p_max);
            double sum = 0.0;
            double term = p_mid;
            for (int32_t j = 0; j < n_max; ++j) {
                sum += term;
                term *= p_mid;
            }

            if (sum < length - 1.0) {
                p_min = p_mid;
            } else {
                p_max = p_mid;
            }
        }
        p = 0.5 * (p_min + p_max);
    }

    std::vector<double> rates;
    rates.reserve(n_max);
    double rate = p;
    for (int32_t i = 0; i < n_max; ++i) {
        rates.push_back(rate);
        rate *= p;
    }

    return rates;
}

const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec) {
    GGML_ASSERT(spec);
    return spec->synth_probs;
}

static bool common_speculative_type_owns_draft_context(common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
        case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
        case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
            return true;
        default:
            return false;
    }
}

void common_validate_draft_kvarn_mode(const common_params_speculative & params) {
    if (params.draft.kvarn.type == LLAMA_KVARN_TYPE_DISABLED) {
        return;
    }

    bool has_supported_owner = false;
    std::vector<std::string> unsupported;
    for (const common_speculative_type type : params.types) {
        if (common_speculative_type_owns_draft_context(type)) {
            if (has_supported_owner) {
                unsupported.push_back(common_speculative_type_to_str(type));
            }
            has_supported_owner = true;
        }
    }

    if (!has_supported_owner || !unsupported.empty()) {
        std::string modes = common_speculative_type_name_str(params.types);
        if (modes.empty()) {
            modes = "none";
        }
        throw std::invalid_argument(string_format(
                "draft KVarN requires exactly one model-backed speculative mode with an owned KV context; selected speculative mode(s): %s. "
                "Choose an ordinary --spec-draft-type-k/v cache type for this mode",
                modes.c_str()));
    }
}

common_params common_base_params_to_speculative(const common_params & params) {
    const bool has_draft = params.speculative.has_dft();

    common_validate_draft_kvarn_mode(params.speculative);

    const auto & params_spec = params.speculative.draft;
    common_params result = params;

    result.n_ubatch = params_spec.n_ubatch > 0 ? params_spec.n_ubatch :
            params_spec.n_ubatch_inherit_target ? params.n_ubatch : 128;

    result.embedding    = false;
    result.pooling_type = LLAMA_POOLING_TYPE_UNSPECIFIED;

    if (has_draft) {
        // default to global devices value
        if (!params_spec.devices.empty()) {
            result.devices           = params_spec.devices;
        }
        result.model                 = params_spec.mparams;
        result.n_gpu_layers          = params_spec.n_gpu_layers;
        result.tensor_buft_overrides = params_spec.tensor_buft_overrides;

        // A tensor split is a topology property of the model being loaded, not
        // a global property that can be inherited from the target.  In
        // particular, a single explicitly selected draft device cannot form a
        // tensor-split meta device.  Keep upstream's split behavior for true
        // multi-device drafts, but collapse the degenerate topology before
        // model fitting and buffer placement see it.
        const size_t n_draft_devices = std::count_if(
            result.devices.begin(), result.devices.end(), [](ggml_backend_dev_t dev) { return dev != nullptr; });
        if (!result.devices.empty() && n_draft_devices <= 1) {
            result.split_mode = LLAMA_SPLIT_MODE_NONE;
            std::fill(std::begin(result.tensor_split), std::end(result.tensor_split), 0.0f);
        }

        if (params_spec.cpuparams.n_threads > 0) {
            result.cpuparams.n_threads       = params_spec.cpuparams.n_threads;
            result.cpuparams_batch.n_threads = params_spec.cpuparams_batch.n_threads;
        }
    }

    result.cache_type_k = params_spec.cache_type_k;
    result.cache_type_v = params_spec.cache_type_v;
    result.cache_kvarn_bits_k = params_spec.cache_kvarn_bits_k;
    result.cache_kvarn_bits_v = params_spec.cache_kvarn_bits_v;
    result.cache_kvarn_swa_bits_k = 0;
    result.cache_kvarn_swa_bits_v = 0;
    result.kvarn = params_spec.kvarn;
    result.kvarn.swa_key_bits = 0;
    result.kvarn.swa_value_bits = 0;
    result.kv_tail_tokens = "0";
    result.kv_tail_type   = GGML_TYPE_F16;
    result.n_outputs_max = params.n_parallel;
    result.n_outputs_max_per_seq = 1;

    if (params_spec.n_ubatch > 0) {
        result.n_ubatch = params_spec.n_ubatch;
    }

    // the MoE cache is only used by the target context
    result.moe_cache_size = 0;

    // dflash/dspark decode the whole noise block in a single pass and sample every block position on the backend
    // TODO: refactor such properties to be announced by the speculative types
    //       something like `struct common_speculative_type_props common_speculative_type_get_props(...);`
    const bool has_block_draft = std::any_of(
        params.speculative.types.begin(), params.speculative.types.end(),
        [](common_speculative_type t) {
            return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR;
        });
    if (has_block_draft) {
        // per-seq output positions: DFlash decodes anchor + n_max masks (n_max + 1); DSpark n_max -> +1 covers both
        const int32_t per_seq = std::max(1, params_spec.n_max + 1);
        if (params_spec.n_ubatch == 0 && !params_spec.n_ubatch_inherit_target) {
            // All active slots' non-causal noise blocks must fit in one micro-batch.
            result.n_ubatch = (int32_t) std::max<int64_t>(128,
                    std::min<int64_t>(INT32_MAX, (int64_t) params.n_parallel * per_seq));
        }
        result.n_outputs_max = params.n_parallel * per_seq;
        if (params_spec.backend_sampling) {
            result.n_outputs_max_per_seq = per_seq;
        }
    }

    return result;
}

struct common_speculative_init_result::impl {
    impl() = default;
    ~impl() = default;

    // note: the order in which model, context, etc. are declared matters because their destructors will be called bottom-to-top
    llama_model_ptr   model;
    llama_context_ptr context;
};

common_speculative_init_result::common_speculative_init_result(
    common_params & params,
      llama_model * model_tgt,
    llama_context * ctx_tgt) :
    pimpl(new impl{}) {
    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp = std::find(params.speculative.types.begin(),
                                    params.speculative.types.end(),
                                    COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();
    const bool spec_dflash = std::any_of(
        params.speculative.types.begin(), params.speculative.types.end(),
        [](common_speculative_type type) {
            return type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH ||
                   type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK ||
                   type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
                   type == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR;
        });

    common_params params_dft = common_base_params_to_speculative(params);
    auto mparams = common_model_params_to_llama(params_dft);
    auto cparams = common_context_params_to_llama(params_dft);

    if (spec_mtp) {
        cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    }

    // the draft context holds as many tokens per sequence as the target context
    cparams.n_ctx = llama_n_ctx(ctx_tgt);

    // note: for small models maybe we can set this to the maximum possible draft from all speculative types
    //       the extra memory for small models is likely negligible?
    cparams.n_rs_seq  = 0;
    cparams.ctx_other = ctx_tgt;
    cparams.kv_tail_tokens = 0;
    cparams.kv_tail_type   = GGML_TYPE_F16;

    std::string model_path;
    if (has_draft) {
        model_path = params.speculative.draft.mparams.path;
        LOG_INF("%s: loading draft model '%s'\n", __func__, model_path.c_str());

        llama_model * model_dft = common_model_load(params.speculative.draft.mparams.get_paths(), mparams);
        if (model_dft == NULL) {
            LOG_ERR("%s: failed to load draft model, '%s'\n", __func__, model_path.c_str());
            return;
        }

        pimpl->model.reset(model_dft);

        // DFlash block attention is non-causal unless the model explicitly
        // declares otherwise. Bind this before context validation, graph
        // reservation, and KVarN memory construction.
        if (spec_dflash) {
            cparams.attention_type = common_speculative_dflash_causal_attn(model_dft)
                ? LLAMA_ATTENTION_TYPE_CAUSAL
                : LLAMA_ATTENTION_TYPE_NON_CAUSAL;
        }

        llama_context * ctx_dft = llama_init_from_model(model_dft, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create draft context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    } else if (spec_mtp) {
        model_path = params.model.path;

        LOG_INF("%s: creating MTP draft context against the target model '%s'\n", __func__, model_path.c_str());

        llama_context * ctx_dft = llama_init_from_model(model_tgt, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    }

    if (pimpl->context) {
        LOG_INF("%s: target context: n_batch=%u, n_ubatch=%u; draft context: n_batch=%u, n_ubatch=%u\n",
                __func__, llama_n_batch(ctx_tgt), llama_n_ubatch(ctx_tgt),
                llama_n_batch(pimpl->context.get()), llama_n_ubatch(pimpl->context.get()));
    }
}

common_speculative_init_result::~common_speculative_init_result() = default;

llama_model * common_speculative_init_result::model() {
    return pimpl->model.get();
}

llama_context * common_speculative_init_result::context() {
    return pimpl->context.get();
}

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt) {
    return std::make_unique<common_speculative_init_result>(params, model_tgt, ctx_tgt);
}

common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft) {
    const int64_t per_seq = 1 + (int64_t) std::max(0, n_draft);
    const int64_t total   = (int64_t) n_parallel * per_seq;

    return {
        /* .total   = */ (int32_t) std::min<int64_t>(n_batch, total),
        /* .per_seq = */ (int32_t) std::min<int64_t>(n_batch, per_seq),
    };
}

// initialization of the speculative decoding system
//
common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq) {
    const bool has_replay_memo = std::find(params.types.begin(), params.types.end(),
            COMMON_SPECULATIVE_TYPE_REPLAY_MEMO) != params.types.end();
    if (has_replay_memo && (params.has_synth() || params.replay_memo.n_max < 1 || params.replay_memo.n_max > 1024)) {
        throw std::invalid_argument("replay-memo requires real target verification and n_max between 1 and 1024");
    }
    const bool has_archive_suffix = std::find(params.types.begin(), params.types.end(),
            COMMON_SPECULATIVE_TYPE_ARCHIVE_SUFFIX) != params.types.end();
    if (has_archive_suffix && (params.has_synth() || params.archive_suffix.n_max < 1 ||
            params.archive_suffix.n_max > 1024 || params.archive_suffix.min_match < 1 ||
            params.archive_suffix.max_resident_bytes == 0)) {
        throw std::invalid_argument("archive-suffix requires real target verification and positive valid bounds");
    }
    const bool has_grammar_forced = std::find(params.types.begin(), params.types.end(),
            COMMON_SPECULATIVE_TYPE_GRAMMAR_FORCED) != params.types.end();
    if (has_grammar_forced && params.has_synth()) {
        throw std::invalid_argument("grammar-forced cannot be combined with synthetic speculative acceptance");
    }
    if (has_grammar_forced && (params.grammar_forced.n_max < 1 || params.grammar_forced.n_max > 1024)) {
        throw std::invalid_argument("grammar-forced n_max must be between 1 and 1024 inclusive");
    }
    // Compute the implementations to use based on the config and their order of preference
    std::vector<common_speculative_config> configs = {}; // list of speculative configs to try
    {
        uint32_t enabled_configs = common_get_enabled_speculative_configs(params.types);

        // the DFlash family types share the draft context, so one run uses at most one of them
        const uint32_t dflash_configs = enabled_configs & (
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)  | (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) |
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) | (1u << COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR));
        if (dflash_configs & (dflash_configs - 1)) {
            throw std::runtime_error("draft-dflash, draft-dflash2, draft-dspark and draft-lilicorr cannot be combined");
        }

        auto add_config_if_enabled = [&](common_speculative_type type, bool available = true) {
            if (available && (enabled_configs & (1u << type))) {
                configs.emplace_back(type, params);
            }
        };

        // when adding a new type - update here the logic above
        static_assert(COMMON_SPECULATIVE_TYPE_COUNT == 21);

        // this list here defines the priority of the speculators
        // the one with highest priority are listed first
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_GRAMMAR_FORCED);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_REPLAY_MEMO);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_ARCHIVE_SUFFIX);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_SSSD);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_JACOBI);
    add_config_if_enabled(COMMON_SPECULATIVE_TYPE_GOOSE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_KNAPSPEC);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_BITPLANE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MOD);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE);

        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_MTP,      params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2,  params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR, params.draft.ctx_dft != nullptr);
    }

    std::vector<std::unique_ptr<common_speculative_impl>> impls = {};

    for (const common_speculative_config & config : configs) {
        switch (config.type) {
            case COMMON_SPECULATIVE_TYPE_NONE:
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_simple>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_eagle3>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_mtp>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: {
                common_speculative_type type_model = COMMON_SPECULATIVE_TYPE_NONE;
                switch (llama_model_dflash_variant(llama_get_model(config.params.draft.ctx_dft))) {
                    case LLAMA_DFLASH_VARIANT_DFLASH:   type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;   break;
                    case LLAMA_DFLASH_VARIANT_DFLASH2:  type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;  break;
                    case LLAMA_DFLASH_VARIANT_DSPARK:   type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;   break;
                    case LLAMA_DFLASH_VARIANT_LILICORR: type_model = COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR; break;
                    case LLAMA_DFLASH_VARIANT_NONE:     break;
                }
                if (type_model == COMMON_SPECULATIVE_TYPE_NONE) {
                    throw std::runtime_error(string_format("--spec-type %s requires a DFlash draft model",
                            common_speculative_type_to_str(config.type).c_str()));
                }

                // draft-dflash runs every DFlash family draft, the other types must match the head of the draft
                if (config.type != COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH && config.type != type_model) {
                    throw std::runtime_error(string_format("--spec-type %s does not match the draft model: use %s",
                            common_speculative_type_to_str(config.type).c_str(), common_speculative_type_to_str(type_model).c_str()));
                }

                switch (type_model) {
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dspark>(config.params, n_seq));
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dflash2>(config.params, n_seq));
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_lilicorr>(config.params, n_seq));
                        break;
                    default:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(config.params, n_seq));
                        break;
                }
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE: {
                common_ngram_map ngram_map = get_common_ngram_map(config.type, config.params.ngram_simple);

                uint16_t ngram_size_key   = ngram_map.size_key;
                uint16_t mgram_size_value = ngram_map.size_value;

                auto config_simple = common_ngram_simple_config {
                    /* .size_ngram = */ ngram_size_key,
                    /* .size_mgram = */ mgram_size_value
                };
                auto state = std::make_unique<common_speculative_impl_ngram_simple>(
                    /* .params = */ config.params,
                    /* .n_seq  = */ n_seq,
                    /* .state  = */ config_simple
                );
                impls.push_back(std::move(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k4v), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_mod>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE: {
                impls.push_back(create_state_ngram_cache(config, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_GRAMMAR_FORCED: {
                impls.push_back(std::make_unique<common_speculative_impl_grammar_forced>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_ARCHIVE_SUFFIX: {
                impls.push_back(std::make_unique<common_speculative_impl_archive_suffix>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_REPLAY_MEMO: {
                impls.push_back(std::make_unique<common_speculative_impl_replay_memo>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_SSSD: {
                impls.push_back(std::make_unique<common_speculative_impl_sssd>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_JACOBI: {
                impls.push_back(std::make_unique<common_speculative_impl_jacobi>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_GOOSE: {
                impls.push_back(std::make_unique<common_speculative_impl_goose>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_KNAPSPEC: {
                impls.push_back(std::make_unique<common_speculative_impl_knapspec>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_BITPLANE: {
                impls.push_back(std::make_unique<common_speculative_impl_bitplane>(config.params, n_seq));
                break;
            }
            default:
                break;
        }
    }

    if (impls.empty()) {
        SPC_TRC("%s", "no implementations specified for speculative decoding\n");
        return nullptr;
    }

    // the n-gram drafters ignore p_min, and DSpark uses it as the cutoff of its confidence head
    const bool uses_p_min = std::any_of(impls.begin(), impls.end(), [](const auto & impl) {
        switch (impl->type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
            case COMMON_SPECULATIVE_TYPE_GRAMMAR_FORCED:
            case COMMON_SPECULATIVE_TYPE_ARCHIVE_SUFFIX:
            case COMMON_SPECULATIVE_TYPE_REPLAY_MEMO:
            case COMMON_SPECULATIVE_TYPE_SSSD:
            case COMMON_SPECULATIVE_TYPE_JACOBI:
            case COMMON_SPECULATIVE_TYPE_KNAPSPEC:
                return false;
            default:
                return true;
        }
    });

    if (params.draft.probabilistic && params.draft.p_min > 0.0f && uses_p_min) {
        LOG_WRN("%s: --spec-draft-p-min %.2f stops sampled drafts early, consider setting it to 0 with --spec-draft-sampling probabilistic\n",
                __func__, (double) params.draft.p_min);
    }

    common_speculative_ptr result(new common_speculative {
        /* .dparams     = */ common_speculative_draft_params_vec(n_seq),
        /* .impls       = */ std::move(impls),
        /* .impl_last   = */ std::vector<common_speculative_impl *>(n_seq, nullptr),
        /* .synth_probs = */ {},
    });

    const int32_t n_max_configured = common_speculative_n_max(&params);
    const int32_t n_max_effective  = common_speculative_n_max(result.get());
    const auto rates = common_speculative_synth_rates_resolve(&params, n_max_effective);

    std::vector<std::string> rates_str;
    rates_str.reserve(rates.size());
    result->synth_probs.reserve(rates.size());
    double rate_prev = 1.0;
    double acceptance_length = 1.0;
    for (const double rate : rates) {
        result->synth_probs.push_back(rate_prev > 0.0 ? rate / rate_prev : 0.0);
        rates_str.push_back(string_format("%.6g", rate));
        rate_prev = rate;
        acceptance_length += rate;
    }
    if (!result->synth_probs.empty()) {
        SPC_WRN("%s", "synthetic speculative acceptance is enabled for benchmarking; generated output is not valid\n");
        if (n_max_effective != n_max_configured) {
            SPC_WRN("synthetic acceptance draft limit was reduced from %d to %d by the initialized speculative implementations\n",
                    n_max_configured, n_max_effective);
        }
        SPC_INF("synthetic acceptance: n_max = %zu, mean length = %.6f, rates = [%s]\n",
                rates.size(), acceptance_length, string_join(rates_str, ", ").c_str());
    }

    return result.release();
}

void common_speculative_set_target_context(common_speculative * spec, llama_context * ctx_tgt) {
    if (spec == nullptr) {
        return;
    }
    for (auto & impl : spec->impls) {
        if (impl->type == COMMON_SPECULATIVE_TYPE_JACOBI) {
            static_cast<common_speculative_impl_jacobi *>(impl.get())->ctx_tgt = ctx_tgt;
        } else if (impl->type == COMMON_SPECULATIVE_TYPE_KNAPSPEC) {
            static_cast<common_speculative_impl_knapspec *>(impl.get())->ctx_tgt = ctx_tgt;
        }
    }
}

void common_speculative_free(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    delete spec;
}

common_speculative_draft_params & common_speculative_get_draft_params(
        common_speculative * spec,
        llama_seq_id seq_id) {
    GGML_ASSERT(spec);
    GGML_ASSERT(seq_id < (llama_seq_id) spec->dparams.size());

    return spec->dparams[seq_id];
}

void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt) {
    if (spec == nullptr) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < spec->dparams.size());
    spec->dparams[seq_id].sampler = nullptr;

    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_begin_us, !impl->gen_perf);
        impl->begin(seq_id, prompt);
        impl->n_call_begin++;
    }
}

bool common_speculative_process(common_speculative * spec, const common_batch & batch) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }

    for (auto & impl : spec->impls) {
        result = result && impl->process(batch);
    }

    return result;
}

bool common_speculative_dflash_can_defer(common_speculative * spec) {
    if (spec == nullptr || spec->impls.size() != 1 ||
            spec->impls.front()->type != COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) {
        return false;
    }
    return static_cast<common_speculative_impl_draft_dflash *>(spec->impls.front().get())->can_defer_features();
}

bool common_speculative_dflash_inject_rows(common_speculative * spec, llama_seq_id seq_id,
        int32_t first_row, llama_pos first_pos, int32_t count) {
    GGML_ASSERT(common_speculative_dflash_can_defer(spec));
    return static_cast<common_speculative_impl_draft_dflash *>(spec->impls.front().get())->inject_rows(
            seq_id, first_row, first_pos, count);
}

void common_speculative_prefer_draft_type(common_speculative * spec, common_speculative_type type) {
    if (spec == nullptr || spec->impls.size() < 2) {
        return;
    }
    // Stable: implementations of the same type keep their registration order,
    // and the chained draft loop stops at the first one that produces tokens.
    std::stable_partition(spec->impls.begin(), spec->impls.end(),
            [type](const std::unique_ptr<common_speculative_impl> & impl) {
                return impl->type == type;
            });
}

bool common_speculative_has_type(const common_speculative * spec, common_speculative_type type) {
    if (spec == nullptr) {
        return false;
    }
    return std::any_of(spec->impls.begin(), spec->impls.end(),
            [type](const std::unique_ptr<common_speculative_impl> & impl) {
                return impl->type == type;
            });
}

void common_speculative_draft(common_speculative * spec) {    if (spec == nullptr) {
        return;
    }

    auto & dparams = spec->dparams;
    struct sampler_reset_guard {
        common_speculative_draft_params_vec & dparams;
        ~sampler_reset_guard() {
            for (auto & dp : dparams) {
                dp.sampler = nullptr;
            }
        }
    } sampler_guard { dparams };

    {
        int n_drafting = 0;

        for (auto & dp : dparams) {
            GGML_ASSERT(!dp.drafting || dp.result->empty());

            if (dp.drafting) {
                n_drafting++;
            }
        }
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            if (dparams[seq_id].drafting) {
                spec->impl_last[seq_id] = nullptr;
            }
        }

        if (n_drafting == 0) {
            return;
        }
    }

    for (auto & impl : spec->impls) {
        {
            common_time_meas tm(impl->t_draft_us, !impl->gen_perf);
            impl->draft(dparams);
            impl->n_call_draft++;
        }

        int n_drafting = 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            auto & result = *dp.result;

            // a new draft has been sampled
            if (dp.drafting && !result.empty()) {
                dp.drafting = false;

                if (dp.n_max > 0) {
                    if (!result.empty() && (int) result.size() > dp.n_max) {
                        SPC_DBG("truncating draft to %d tokens\n", dp.n_max);
                        result.resize(dp.n_max);

                        // trim the candidates only if the drafter produced them (n-gram drafters do not)
                        if (dp.result_q && !dp.result_q->empty()) {
                            dp.result_q->resize(dp.n_max);
                        }
                    }
                }

                if (!result.empty()) {
                    SPC_DBG("called impl %s, hist size = %zu, call_count = %zu, gen = %zu\n",
                            common_speculative_type_to_str(impl.get()->type).c_str(), dp.prompt->size(),
                            impl.get()->n_call_draft, result.size());

                    // remember which implementation was used
                    spec->impl_last[seq_id] = impl.get();

                    impl->n_gen_drafts++;
                    impl->n_gen_tokens += result.size();
                }
            }

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            break;
        }
    }

    // these sequences failed to generate a draft
    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
        auto & dp = dparams[seq_id];

        if (dp.drafting) {
            dp.drafting = false;
        }
    }
}

void common_speculative_accept(common_speculative * spec, llama_seq_id seq_id, uint16_t n_accepted) {
    common_speculative_impl * impl = spec->impl_last[seq_id];

    if (impl == nullptr) {
        GGML_ASSERT(n_accepted == 0);
        return;
    }

    {
        common_time_meas tm(impl->t_accept_us, !impl->gen_perf);

        if (impl->n_acc_tokens_per_pos.size() < n_accepted) {
            impl->n_acc_tokens_per_pos.resize(n_accepted, 0);
        }

        for (size_t i = 0; i < n_accepted; ++i) {
            impl->n_acc_tokens_per_pos[i]++;
        }

        if (n_accepted > 0) {
            impl->n_acc_drafts++;
            impl->n_acc_tokens += n_accepted;
        }

        impl->accept(seq_id, n_accepted, false);
        impl->n_call_accept++;
    }

    // accept with the rest of the implementations, using is_other == true
    for (auto & impl_other : spec->impls) {
        if (impl_other.get() != impl) {
            impl_other->accept(seq_id, n_accepted, true);
        }
    }
}

// TODO: support the case of more than one speculative implementations having a state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data) {
    data.clear();
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        std::vector<uint8_t> payload;
        if (impl->get_state(seq_id, payload)) {
            constexpr uint32_t magic = 0x43455053; // SPEC
            constexpr uint32_t version = 1;
            const uint32_t type = uint32_t(impl->type);
            const uint64_t payload_size = payload.size();
            uint64_t checksum = 1469598103934665603ULL;
            const auto hash_bytes = [&](const void * ptr, size_t size) {
                const auto * bytes = static_cast<const uint8_t *>(ptr);
                for (size_t i = 0; i < size; ++i) {
                    checksum = (checksum ^ bytes[i])*1099511628211ULL;
                }
            };
            hash_bytes(&magic, sizeof(magic));
            hash_bytes(&version, sizeof(version));
            hash_bytes(&type, sizeof(type));
            hash_bytes(&seq_id, sizeof(seq_id));
            hash_bytes(&payload_size, sizeof(payload_size));
            for (uint8_t byte : payload) {
                checksum = (checksum ^ byte)*1099511628211ULL;
            }
            data.resize(sizeof(magic) + sizeof(version) + sizeof(type) + sizeof(seq_id) +
                    sizeof(payload_size) + sizeof(checksum) + payload.size());
            uint8_t * dst = data.data();
            const auto append = [&](const auto & value) {
                std::memcpy(dst, &value, sizeof(value));
                dst += sizeof(value);
            };
            append(magic);
            append(version);
            append(type);
            append(seq_id);
            append(payload_size);
            append(checksum);
            std::memcpy(dst, payload.data(), payload.size());
            return true;
        }
    }

    return false;
}

namespace {
struct common_speculative_state_view {
    uint32_t type = 0;
    const uint8_t * payload = nullptr;
    size_t payload_size = 0;
};

bool common_speculative_parse_state(
        llama_seq_id seq_id,
        const uint8_t * data,
        size_t data_size,
        common_speculative_state_view & view) {
    constexpr size_t header_size = sizeof(uint32_t)*3 + sizeof(llama_seq_id) + sizeof(uint64_t)*2;
    if (data_size < header_size || data == nullptr) {
        return false;
    }
    const uint8_t * src = data;
    const auto read = [&](auto & value) {
        std::memcpy(&value, src, sizeof(value));
        src += sizeof(value);
    };
    uint32_t magic;
    uint32_t version;
    llama_seq_id saved_seq_id;
    uint64_t payload_size;
    uint64_t checksum;
    read(magic);
    read(version);
    read(view.type);
    read(saved_seq_id);
    read(payload_size);
    read(checksum);
    // The saved sequence ID is provenance, not ownership.  RAM snapshots can
    // be restored into a different server slot, so the envelope must not bind
    // otherwise portable implementation state to its source slot number.
    if (magic != 0x43455053 || version != 1 || saved_seq_id < 0 || seq_id < 0 ||
            payload_size != data_size - header_size) {
        return false;
    }
    uint64_t actual_checksum = 1469598103934665603ULL;
    const auto hash_bytes = [&](const void * ptr, size_t size) {
        const auto * bytes = static_cast<const uint8_t *>(ptr);
        for (size_t i = 0; i < size; ++i) {
            actual_checksum = (actual_checksum ^ bytes[i])*1099511628211ULL;
        }
    };
    hash_bytes(&magic, sizeof(magic));
    hash_bytes(&version, sizeof(version));
    hash_bytes(&view.type, sizeof(view.type));
    hash_bytes(&saved_seq_id, sizeof(saved_seq_id));
    hash_bytes(&payload_size, sizeof(payload_size));
    for (size_t i = 0; i < payload_size; ++i) {
        actual_checksum = (actual_checksum ^ src[i])*1099511628211ULL;
    }
    if (actual_checksum != checksum) {
        return false;
    }
    view.payload = src;
    view.payload_size = size_t(payload_size);
    return true;
}
}

bool common_speculative_validate_state(
        common_speculative * spec,
        llama_seq_id seq_id,
        const std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return data.empty();
    }
    if (data.empty()) {
        return std::all_of(spec->impls.begin(), spec->impls.end(), [&](const auto & impl) {
            return impl->validate_state(seq_id, data);
        });
    }

    common_speculative_state_view view;
    if (!common_speculative_parse_state(seq_id, data.data(), data.size(), view)) {
        return false;
    }
    const std::vector<uint8_t> payload(view.payload, view.payload + view.payload_size);
    for (const auto & impl : spec->impls) {
        if (uint32_t(impl->type) == view.type) {
            return impl->validate_state(seq_id, payload);
        }
    }
    return false;
}

bool common_speculative_validate_replay_memo_state(
        common_speculative * spec,
        llama_seq_id seq_id,
        const std::vector<uint8_t> & data) {
    if (spec == nullptr || data.empty()) {
        return false;
    }
    common_speculative_state_view view;
    if (!common_speculative_parse_state(seq_id, data.data(), data.size(), view) ||
            view.type != uint32_t(COMMON_SPECULATIVE_TYPE_REPLAY_MEMO)) {
        return false;
    }
    return common_speculative_validate_state(spec, seq_id, data);
}

struct common_speculative_state_restore_plan {
    common_speculative * spec = nullptr;
    common_speculative_impl * impl = nullptr;
    llama_seq_id seq_id = -1;
    std::vector<uint8_t> payload;
    bool clear_all = false;
    std::shared_ptr<const common_archive_suffix_provider> archive_provider;
    uint32_t archive_n_vocab = 0;
    uint64_t archive_request_epoch = 0;
    uint64_t archive_provider_revision = 0;
    std::shared_ptr<const common_speculative_replay_provider> replay_provider;
    std::string replay_scope;
    uint32_t replay_n_vocab = 0;
    uint64_t replay_request_epoch = 0;
    uint64_t replay_provider_revision = 0;
};

static void common_speculative_restore_plan_capture_archive_provider(
        common_speculative_state_restore_plan & plan, const common_speculative_impl & impl) {
    if (impl.type != COMMON_SPECULATIVE_TYPE_ARCHIVE_SUFFIX || plan.seq_id < 0 ||
            size_t(plan.seq_id) >= impl.n_seq) return;
    const auto & suffix = static_cast<const common_speculative_impl_archive_suffix &>(impl);
    const auto & info = suffix.sinfos[size_t(plan.seq_id)];
    plan.archive_provider = info.provider;
    plan.archive_n_vocab = info.n_vocab;
    plan.archive_request_epoch = info.request_epoch;
    plan.archive_provider_revision = info.provider_revision;
}

static void common_speculative_restore_plan_capture_replay_provider(
        common_speculative_state_restore_plan & plan, const common_speculative_impl & impl) {
    if (impl.type != COMMON_SPECULATIVE_TYPE_REPLAY_MEMO || plan.seq_id < 0 || size_t(plan.seq_id)>=impl.n_seq) return;
    const auto & replay=static_cast<const common_speculative_impl_replay_memo &>(impl);
    const auto & info=replay.sinfos[size_t(plan.seq_id)];
    plan.replay_provider=info.provider; plan.replay_scope=info.scope; plan.replay_n_vocab=info.n_vocab;
    plan.replay_request_epoch=info.request_epoch; plan.replay_provider_revision=info.provider_revision;
}

namespace {
// One allocation's conservative allocator/alignment allowance for the pinned
// CRT containers, in addition to its actual requested element bytes.
constexpr size_t spec_allocation_pad = 32;
constexpr size_t spec_envelope_bytes = sizeof(uint32_t)*3 + sizeof(llama_seq_id) + sizeof(uint64_t)*2;
bool spec_workspace_add(size_t &total,size_t count,size_t unit=1) {
    if (unit && count > (std::numeric_limits<size_t>::max()-total)/unit) { return false; }
    total += count*unit;return true;
}
}

bool common_speculative_state_workspace_query(const common_speculative * spec,
        llama_seq_id seq_id,common_speculative_state_workspace & out) {
    out = {};
    if (!spec) { return true; }
    if (spec->impls.size()!=1 || seq_id<0) { return false; }
    const auto &base=*spec->impls.front();
    if (uint32_t(seq_id)>=base.n_seq) { return false; }
    if (base.type==COMMON_SPECULATIVE_TYPE_DRAFT_MTP) {
        const auto &mtp=static_cast<const common_speculative_impl_draft_mtp&>(base);
        if (mtp.n_embd<=0 || size_t(seq_id)>=mtp.pending_h.size() || mtp.pending_h[size_t(seq_id)].size()!=size_t(mtp.n_embd)) { return false; }
        size_t payload=sizeof(uint32_t)*3;
        if (!spec_workspace_add(payload,size_t(mtp.n_embd),sizeof(float))) { return false; }
        out.serialized_bytes=spec_envelope_bytes;
        if (!spec_workspace_add(out.serialized_bytes,payload)) { return false; }
        out.export_output_bytes=out.serialized_bytes;
        out.export_scratch_bytes=payload;
        return spec_workspace_add(out.export_output_bytes,spec_allocation_pad) &&
            spec_workspace_add(out.export_scratch_bytes,spec_allocation_pad);
    }
    if (base.type==COMMON_SPECULATIVE_TYPE_NGRAM_MOD) {
        const auto &ngram=static_cast<const common_speculative_impl_ngram_mod&>(base);
        common_params_speculative rebuild_params;
        rebuild_params.types={COMMON_SPECULATIVE_TYPE_NGRAM_MOD};
        if (!spec->synth_probs.empty()) rebuild_params.synth_len=1.0;
        if (!common_speculative_ngram_rebuild_supported(rebuild_params) ||
                ngram.mod.size()!=common_speculative_impl_ngram_mod::table_entries ||
                spec->dparams.size()!=base.n_seq || spec->impl_last.size()!=base.n_seq) { return false; }
        size_t bytes=sizeof(common_speculative)+sizeof(common_speculative_impl_ngram_mod);
        if (!spec_workspace_add(bytes,common_speculative_impl_ngram_mod::table_entries,sizeof(common_ngram_mod::entry_t)) ||
            !spec_workspace_add(bytes,base.n_seq,sizeof(common_speculative_impl_ngram_mod::seq_info)) ||
            !spec_workspace_add(bytes,base.n_seq,sizeof(common_speculative_draft_params)) ||
            !spec_workspace_add(bytes,base.n_seq,sizeof(common_speculative_impl*)) ||
            !spec_workspace_add(bytes,1,sizeof(std::unique_ptr<common_speculative_impl>)) ||
            !spec_workspace_add(bytes,spec->synth_probs.size(),sizeof(double)) ||
            !spec_workspace_add(bytes,8,spec_allocation_pad)) { return false; }
        out.ngram_rebuild_bytes=bytes;return true;
    }
    if (base.type==COMMON_SPECULATIVE_TYPE_NGRAM_CACHE) {
        const auto &ngram=static_cast<const common_speculative_impl_ngram_cache&>(base);
        common_params_speculative rebuild_params;
        rebuild_params.types={COMMON_SPECULATIVE_TYPE_NGRAM_CACHE};
        rebuild_params.ngram_cache=ngram.params;
        if (!spec->synth_probs.empty()) rebuild_params.synth_len=1.0;
        if (!common_speculative_ngram_rebuild_supported(rebuild_params) || ngram.sinfos.size()!=base.n_seq ||
                spec->dparams.size()!=base.n_seq || spec->impl_last.size()!=base.n_seq) { return false; }
        size_t bytes=sizeof(common_speculative)+sizeof(common_speculative_impl_ngram_cache);
        if (!spec_workspace_add(bytes,base.n_seq,sizeof(common_speculative_impl_ngram_cache::seq_info)) ||
            // Each fresh sequence owns four empty unordered_map objects. This
            // conservative allowance covers their MSVC list sentinels and
            // minimum bucket arrays, but not lazy cache contents from drafting.
            !spec_workspace_add(bytes,base.n_seq,4*1024) ||
            !spec_workspace_add(bytes,base.n_seq,sizeof(common_speculative_draft_params)) ||
            !spec_workspace_add(bytes,base.n_seq,sizeof(common_speculative_impl*)) ||
            !spec_workspace_add(bytes,1,sizeof(std::unique_ptr<common_speculative_impl>)) ||
            !spec_workspace_add(bytes,8,spec_allocation_pad)) { return false; }
        out.ngram_rebuild_bytes=bytes;return true;
    }
    if (base.type==COMMON_SPECULATIVE_TYPE_GOOSE) {
        const auto &goose_impl=static_cast<const common_speculative_impl_goose&>(base);
        common_params_speculative rebuild_params;
        rebuild_params.types={COMMON_SPECULATIVE_TYPE_GOOSE};
        rebuild_params.goose=goose_impl.params;
        if (!common_speculative_ngram_rebuild_supported(rebuild_params) ||
                goose_impl.sinfos.size()!=base.n_seq || spec->dparams.size()!=base.n_seq ||
                spec->impl_last.size()!=base.n_seq) return false;
        size_t bytes=sizeof(common_speculative)+sizeof(common_speculative_impl_goose);
        // The adjacency table is rebuilt from the prompt; its bounded capacity is
        // charged here so the rebuild cannot exceed the admitted workspace.
        if (!spec_workspace_add(bytes,base.n_seq,sizeof(common_speculative_impl_goose::seq_info)) ||
            !spec_workspace_add(bytes,base.n_seq*goose_impl.params.max_entries,(goose_impl.params.order+2)*sizeof(int32_t)) ||
            !spec_workspace_add(bytes,base.n_seq,sizeof(common_speculative_draft_params)) ||
            !spec_workspace_add(bytes,base.n_seq,sizeof(common_speculative_impl*)) ||
            !spec_workspace_add(bytes,1,sizeof(std::unique_ptr<common_speculative_impl>)) ||
            !spec_workspace_add(bytes,base.n_seq+8,spec_allocation_pad)) return false;
        out.ngram_rebuild_bytes=bytes;return true;
    }
    if (base.type==COMMON_SPECULATIVE_TYPE_ARCHIVE_SUFFIX) {
        const auto & suffix=static_cast<const common_speculative_impl_archive_suffix&>(base);
        common_params_speculative rebuild_params;
        rebuild_params.types={COMMON_SPECULATIVE_TYPE_ARCHIVE_SUFFIX};
        rebuild_params.archive_suffix=suffix.params;
        if (!common_speculative_ngram_rebuild_supported(rebuild_params) ||
                suffix.sinfos.size()!=base.n_seq || spec->dparams.size()!=base.n_seq ||
                spec->impl_last.size()!=base.n_seq) return false;
        size_t bytes=sizeof(common_speculative)+sizeof(common_speculative_impl_archive_suffix);
        // Rebuild is empty; the server reauthenticates sources and performs a
        // separate resident admission before constructing a new index.
        if (!spec_workspace_add(bytes,base.n_seq,sizeof(common_speculative_impl_archive_suffix::seq_info)) ||
            !spec_workspace_add(bytes,base.n_seq,sizeof(common_speculative_draft_params)) ||
            !spec_workspace_add(bytes,base.n_seq,sizeof(common_speculative_impl*)) ||
            !spec_workspace_add(bytes,1,sizeof(std::unique_ptr<common_speculative_impl>)) ||
            !spec_workspace_add(bytes,base.n_seq+8,spec_allocation_pad)) return false;
        out.ngram_rebuild_bytes=bytes;return true;
    }
    if (base.type==COMMON_SPECULATIVE_TYPE_REPLAY_MEMO) {
        const auto & replay=static_cast<const common_speculative_impl_replay_memo &>(base);
        common_params_speculative rebuild_params; rebuild_params.types={COMMON_SPECULATIVE_TYPE_REPLAY_MEMO};
        rebuild_params.replay_memo.n_max=replay.n_max;
        if (!common_speculative_ngram_rebuild_supported(rebuild_params) || replay.sinfos.size()!=base.n_seq ||
                spec->dparams.size()!=base.n_seq || spec->impl_last.size()!=base.n_seq) return false;
        size_t bytes=sizeof(common_speculative)+sizeof(common_speculative_impl_replay_memo);
        if (!spec_workspace_add(bytes,base.n_seq,sizeof(common_speculative_impl_replay_memo::seq_info)) ||
            !spec_workspace_add(bytes,base.n_seq,sizeof(common_speculative_draft_params)) ||
            !spec_workspace_add(bytes,base.n_seq,sizeof(common_speculative_impl*)) ||
            !spec_workspace_add(bytes,1,sizeof(std::unique_ptr<common_speculative_impl>)) ||
            !spec_workspace_add(bytes,base.n_seq+8,spec_allocation_pad)) return false;
        out.serialized_bytes=spec_envelope_bytes+168;
        out.export_output_bytes=out.serialized_bytes+spec_allocation_pad;
        out.export_scratch_bytes=168+spec_allocation_pad;
        out.ngram_rebuild_bytes=bytes; return true;
    }
    if (base.type==COMMON_SPECULATIVE_TYPE_GRAMMAR_FORCED) {
        const auto & grammar=static_cast<const common_speculative_impl_grammar_forced&>(base);
        common_params_speculative rebuild_params;
        rebuild_params.types={COMMON_SPECULATIVE_TYPE_GRAMMAR_FORCED};
        rebuild_params.grammar_forced=grammar.params;
        if (!common_speculative_ngram_rebuild_supported(rebuild_params) ||
                spec->dparams.size()!=base.n_seq || spec->impl_last.size()!=base.n_seq) { return false; }
        size_t bytes=sizeof(common_speculative)+sizeof(common_speculative_impl_grammar_forced);
        if (!spec_workspace_add(bytes,base.n_seq,sizeof(common_speculative_draft_params)) ||
            !spec_workspace_add(bytes,base.n_seq,sizeof(common_speculative_impl*)) ||
            !spec_workspace_add(bytes,1,sizeof(std::unique_ptr<common_speculative_impl>)) ||
            !spec_workspace_add(bytes,6,spec_allocation_pad)) { return false; }
        out.ngram_rebuild_bytes=bytes;return true;
    }
    if (base.type==COMMON_SPECULATIVE_TYPE_SSSD) {
        const auto & sssd=static_cast<const common_speculative_impl_sssd&>(base);
        common_params_speculative rebuild_params;
        rebuild_params.types={COMMON_SPECULATIVE_TYPE_SSSD};
        rebuild_params.sssd=sssd.params;
        if (!common_speculative_ngram_rebuild_supported(rebuild_params) ||
                sssd.sinfos.size()!=base.n_seq || spec->dparams.size()!=base.n_seq ||
                spec->impl_last.size()!=base.n_seq) { return false; }
        size_t bytes=sizeof(common_speculative)+sizeof(common_speculative_impl_sssd);
        if (!spec_workspace_add(bytes,base.n_seq,sizeof(common_speculative_impl_sssd::seq_info)) ||
            !spec_workspace_add(bytes,base.n_seq,sizeof(common_speculative_draft_params)) ||
            !spec_workspace_add(bytes,base.n_seq,sizeof(common_speculative_impl*)) ||
            !spec_workspace_add(bytes,1,sizeof(std::unique_ptr<common_speculative_impl>)) ||
            !spec_workspace_add(bytes,base.n_seq+8,spec_allocation_pad)) { return false; }
        out.serialized_bytes=spec_envelope_bytes+sizeof(common_speculative_impl_sssd::state_wire);
        out.export_output_bytes=out.serialized_bytes+spec_allocation_pad;
        out.export_scratch_bytes=sizeof(common_speculative_impl_sssd::state_wire)+spec_allocation_pad;
        out.ngram_rebuild_bytes=bytes;return true;
    }
    if (base.type==COMMON_SPECULATIVE_TYPE_JACOBI) {
        const auto & jac=static_cast<const common_speculative_impl_jacobi&>(base);
        common_params_speculative rebuild_params;
        rebuild_params.types={COMMON_SPECULATIVE_TYPE_JACOBI};
        rebuild_params.jacobi=jac.params;
        if (!common_speculative_ngram_rebuild_supported(rebuild_params) ||
                jac.sinfos.size()!=base.n_seq || spec->dparams.size()!=base.n_seq ||
                spec->impl_last.size()!=base.n_seq) { return false; }
        size_t bytes=sizeof(common_speculative)+sizeof(common_speculative_impl_jacobi);
        if (!spec_workspace_add(bytes,base.n_seq,sizeof(common_speculative_impl_jacobi::seq_info)) ||
            !spec_workspace_add(bytes,base.n_seq,sizeof(common_speculative_draft_params)) ||
            !spec_workspace_add(bytes,base.n_seq,sizeof(common_speculative_impl*)) ||
            !spec_workspace_add(bytes,1,sizeof(std::unique_ptr<common_speculative_impl>)) ||
            !spec_workspace_add(bytes,base.n_seq+8,spec_allocation_pad)) { return false; }
        out.serialized_bytes=spec_envelope_bytes+sizeof(common_speculative_impl_jacobi::state_wire);
        out.export_output_bytes=out.serialized_bytes+spec_allocation_pad;
        out.export_scratch_bytes=sizeof(common_speculative_impl_jacobi::state_wire)+spec_allocation_pad;
        out.ngram_rebuild_bytes=bytes;return true;
    }
    if (base.type==COMMON_SPECULATIVE_TYPE_KNAPSPEC) {
        const auto & ks=static_cast<const common_speculative_impl_knapspec&>(base);
        common_params_speculative rebuild_params;
        rebuild_params.types={COMMON_SPECULATIVE_TYPE_KNAPSPEC};
        rebuild_params.knapspec=ks.params;
        if (!common_speculative_ngram_rebuild_supported(rebuild_params) ||
                ks.sinfos.size()!=base.n_seq || spec->dparams.size()!=base.n_seq ||
                spec->impl_last.size()!=base.n_seq) { return false; }
        size_t bytes=sizeof(common_speculative)+sizeof(common_speculative_impl_knapspec);
        if (!spec_workspace_add(bytes,base.n_seq,sizeof(common_speculative_impl_knapspec::seq_info)) ||
            !spec_workspace_add(bytes,base.n_seq,sizeof(common_speculative_draft_params)) ||
            !spec_workspace_add(bytes,base.n_seq,sizeof(common_speculative_impl*)) ||
            !spec_workspace_add(bytes,1,sizeof(std::unique_ptr<common_speculative_impl>)) ||
            !spec_workspace_add(bytes,base.n_seq+8,spec_allocation_pad)) { return false; }
        out.serialized_bytes=spec_envelope_bytes+sizeof(common_speculative_impl_knapspec::state_wire);
        out.export_output_bytes=out.serialized_bytes+spec_allocation_pad;
        out.export_scratch_bytes=sizeof(common_speculative_impl_knapspec::state_wire)+spec_allocation_pad;
        out.ngram_rebuild_bytes=bytes;return true;
    }
    return false;
}

bool common_speculative_ngram_rebuild_supported(const common_params_speculative & params) {
    if (params.has_synth() || params.has_dft() || params.draft.ctx_dft != nullptr) {
        return false;
    }
    auto effective_type = COMMON_SPECULATIVE_TYPE_NONE;
    // CLI flags append to the default NONE entry. Repeated flags for
    // the same mode are also equivalent to one effective mode.
    for (const auto type : params.types) {
        if (type == COMMON_SPECULATIVE_TYPE_NONE) continue;
        if (effective_type != COMMON_SPECULATIVE_TYPE_NONE && effective_type != type) return false;
        effective_type = type;
    }
    if (effective_type == COMMON_SPECULATIVE_TYPE_NGRAM_MOD) return true;
    if (effective_type == COMMON_SPECULATIVE_TYPE_GOOSE) {
        return params.goose.n_max >= 1 && params.goose.n_max <= 64 &&
               params.goose.order >= 1 && params.goose.order <= 16 &&
               params.goose.max_entries >= 16;
    }
    if (effective_type == COMMON_SPECULATIVE_TYPE_GRAMMAR_FORCED) {
        return params.grammar_forced.n_max >= 1 && params.grammar_forced.n_max <= 1024;
    }
    if (effective_type == COMMON_SPECULATIVE_TYPE_ARCHIVE_SUFFIX) {
        return params.archive_suffix.n_max >= 1 && params.archive_suffix.n_max <= 1024 &&
                params.archive_suffix.min_match >= 1 && params.archive_suffix.max_resident_bytes > 0;
    }
    if (effective_type == COMMON_SPECULATIVE_TYPE_REPLAY_MEMO) {
        return params.replay_memo.n_max>=1 && params.replay_memo.n_max<=1024;
    }
    if (effective_type == COMMON_SPECULATIVE_TYPE_SSSD) {
        return params.sssd.n_max >= 1 && params.sssd.n_max <= 1024 && params.sssd.min_match >= 1;
    }
    if (effective_type == COMMON_SPECULATIVE_TYPE_JACOBI) {
        return params.jacobi.n_max >= 1 && params.jacobi.n_max <= 1024 && params.jacobi.min_match >= 1;
    }
    if (effective_type == COMMON_SPECULATIVE_TYPE_KNAPSPEC) {
        return params.knapspec.n_max >= 1 && params.knapspec.n_max <= 64;
    }
    return effective_type == COMMON_SPECULATIVE_TYPE_NGRAM_CACHE &&
            params.ngram_cache.lookup_cache_static.empty() &&
            params.ngram_cache.lookup_cache_dynamic.empty();
}

bool common_speculative_state_prepare_workspace_query(const common_speculative * spec,
        llama_seq_id seq_id,const uint8_t *data,size_t size,size_t &bytes) {
    bytes=0;common_speculative_state_workspace supported;
    if (!common_speculative_state_workspace_query(spec,seq_id,supported)) { return false; }
    bytes=sizeof(common_speculative_state_restore_plan)+spec_allocation_pad;
    // Capturing a replay provider in the restore plan copies its scope string.
    // Charge that transient heap buffer even for the empty-state restore path;
    // the shared provider itself is only a refcounted pointer copy.
    if (spec && spec->impls.size()==1 &&
            spec->impls.front()->type==COMMON_SPECULATIVE_TYPE_REPLAY_MEMO) {
        const auto & replay=static_cast<const common_speculative_impl_replay_memo &>(*spec->impls.front());
        if (size_t(seq_id)>=replay.sinfos.size()) { bytes=0;return false; }
        const size_t scope_bytes=replay.sinfos[size_t(seq_id)].scope.size();
        if (scope_bytes && (!spec_workspace_add(bytes,scope_bytes) ||
                !spec_workspace_add(bytes,1) || !spec_workspace_add(bytes,spec_allocation_pad))) {
            bytes=0;return false;
        }
    }
    if (!size) { return true; }
    if (!spec || !supported.serialized_bytes || size!=supported.serialized_bytes) { bytes=0;return false; }
    common_speculative_state_view view;
    if (!common_speculative_parse_state(seq_id,data,size,view) ||
        view.type!=uint32_t(spec->impls.front()->type) ||
        !spec_workspace_add(bytes,view.payload_size) || !spec_workspace_add(bytes,spec_allocation_pad)) { bytes=0;return false; }
    return true;
}

common_speculative * common_speculative_ngram_rebuild_init(const common_speculative * source) {
    common_speculative_state_workspace bounds;
    if (!common_speculative_state_workspace_query(source,0,bounds) || !bounds.ngram_rebuild_bytes) { return nullptr; }
    try {
        const auto &base=*source->impls.front();
        auto result=std::make_unique<common_speculative>();
        result->dparams.resize(base.n_seq);
        result->impl_last.resize(base.n_seq,nullptr);
        result->impls.reserve(1);
        if (base.type==COMMON_SPECULATIVE_TYPE_NGRAM_MOD) {
            const auto &original=static_cast<const common_speculative_impl_ngram_mod&>(base);
            auto impl=std::make_unique<common_speculative_impl_ngram_mod>(original.params,original.n_seq,original.verbose);
            impl->n_max=original.n_max;
            result->impls.push_back(std::move(impl));
        } else if (base.type==COMMON_SPECULATIVE_TYPE_NGRAM_CACHE) {
            const auto &original=static_cast<const common_speculative_impl_ngram_cache&>(base);
            common_params_speculative params;
            params.types={COMMON_SPECULATIVE_TYPE_NGRAM_CACHE};
            params.ngram_cache=original.params;
            result->impls.push_back(std::make_unique<common_speculative_impl_ngram_cache>(
                    params,original.n_seq,original.n_draft));
        } else if (base.type==COMMON_SPECULATIVE_TYPE_ARCHIVE_SUFFIX) {
            const auto & original=static_cast<const common_speculative_impl_archive_suffix&>(base);
            common_params_speculative params;
            params.types={COMMON_SPECULATIVE_TYPE_ARCHIVE_SUFFIX};
            params.archive_suffix=original.params;
            result->impls.push_back(std::make_unique<common_speculative_impl_archive_suffix>(params,original.n_seq));
        } else if (base.type==COMMON_SPECULATIVE_TYPE_REPLAY_MEMO) {
            const auto & original=static_cast<const common_speculative_impl_replay_memo&>(base);
            common_params_speculative params; params.types={COMMON_SPECULATIVE_TYPE_REPLAY_MEMO};
            params.replay_memo.n_max=original.n_max;
            result->impls.push_back(std::make_unique<common_speculative_impl_replay_memo>(params,original.n_seq));
        } else if (base.type==COMMON_SPECULATIVE_TYPE_GRAMMAR_FORCED) {
            const auto & original=static_cast<const common_speculative_impl_grammar_forced&>(base);
            common_params_speculative params;
            params.types={COMMON_SPECULATIVE_TYPE_GRAMMAR_FORCED};
            params.grammar_forced=original.params;
            result->impls.push_back(std::make_unique<common_speculative_impl_grammar_forced>(
                    params,original.n_seq));
        } else if (base.type==COMMON_SPECULATIVE_TYPE_SSSD) {
            const auto & original=static_cast<const common_speculative_impl_sssd&>(base);
            common_params_speculative params;
            params.types={COMMON_SPECULATIVE_TYPE_SSSD};
            params.sssd=original.params;
            result->impls.push_back(std::make_unique<common_speculative_impl_sssd>(
                    params,original.n_seq));
        } else if (base.type==COMMON_SPECULATIVE_TYPE_JACOBI) {
            const auto & original=static_cast<const common_speculative_impl_jacobi&>(base);
            common_params_speculative params;
            params.types={COMMON_SPECULATIVE_TYPE_JACOBI};
            params.jacobi=original.params;
            result->impls.push_back(std::make_unique<common_speculative_impl_jacobi>(
                    params,original.n_seq));
        } else if (base.type==COMMON_SPECULATIVE_TYPE_KNAPSPEC) {
            const auto & original=static_cast<const common_speculative_impl_knapspec&>(base);
            common_params_speculative params;
            params.types={COMMON_SPECULATIVE_TYPE_KNAPSPEC};
            params.knapspec=original.params;
            result->impls.push_back(std::make_unique<common_speculative_impl_knapspec>(
                    params,original.n_seq));
        } else {
            return nullptr;
        }
        return result.release();
    } catch (const std::bad_alloc &) { return nullptr; }
}

common_speculative_state_restore_plan * common_speculative_prepare_state(
        common_speculative * spec,
        llama_seq_id seq_id,
        const uint8_t * data,
        size_t size) {
    try {
        auto plan = std::make_unique<common_speculative_state_restore_plan>();
        plan->spec = spec;
        plan->seq_id = seq_id;

        if (spec == nullptr) {
            return size == 0 ? plan.release() : nullptr;
        }
        if (size == 0) {
            const std::vector<uint8_t> empty;
            if (!std::all_of(spec->impls.begin(), spec->impls.end(), [&](const auto & impl) {
                        return impl->validate_state(seq_id, empty);
                    })) {
                return nullptr;
            }
            plan->clear_all = true;
            for (const auto & impl : spec->impls) {
                common_speculative_restore_plan_capture_archive_provider(*plan, *impl);
                common_speculative_restore_plan_capture_replay_provider(*plan, *impl);
            }
            return plan.release();
        }

        common_speculative_state_view view;
        if (!common_speculative_parse_state(seq_id, data, size, view)) {
            return nullptr;
        }
        plan->payload.assign(view.payload, view.payload + view.payload_size);
        for (auto & impl : spec->impls) {
            if (uint32_t(impl->type) == view.type) {
                if (!impl->validate_state(seq_id, plan->payload)) {
                    return nullptr;
                }
                plan->impl = impl.get();
                common_speculative_restore_plan_capture_archive_provider(*plan, *impl);
                common_speculative_restore_plan_capture_replay_provider(*plan, *impl);
                return plan.release();
            }
        }
    } catch (const std::bad_alloc &) {
        return nullptr;
    }
    return nullptr;
}

void common_speculative_state_restore_plan_commit(common_speculative_state_restore_plan * plan) {
    GGML_ASSERT(plan != nullptr);
    if (plan->spec == nullptr) {
        return;
    }
    GGML_ASSERT(plan->seq_id >= 0 && (size_t) plan->seq_id < plan->spec->dparams.size());
    plan->spec->dparams[plan->seq_id].sampler = nullptr;
    if (plan->clear_all) {
        const std::vector<uint8_t> empty;
        for (auto & impl : plan->spec->impls) {
            if (impl->type == COMMON_SPECULATIVE_TYPE_ARCHIVE_SUFFIX) {
                auto & suffix = static_cast<common_speculative_impl_archive_suffix &>(*impl);
                suffix.restore_transient_provider(plan->seq_id, plan->archive_provider,
                        plan->archive_n_vocab, plan->archive_request_epoch, plan->archive_provider_revision);
            } else if (impl->type == COMMON_SPECULATIVE_TYPE_REPLAY_MEMO) {
                auto & replay=static_cast<common_speculative_impl_replay_memo &>(*impl);
                replay.restore_provider(plan->seq_id,plan->replay_provider,plan->replay_scope,
                        plan->replay_n_vocab,plan->replay_request_epoch,plan->replay_provider_revision,{});
            } else {
                GGML_ASSERT(impl->set_state(plan->seq_id, empty));
            }
        }
        return;
    }
    GGML_ASSERT(plan->impl != nullptr);
    if (plan->impl->type == COMMON_SPECULATIVE_TYPE_ARCHIVE_SUFFIX) {
        auto & suffix = static_cast<common_speculative_impl_archive_suffix &>(*plan->impl);
        suffix.restore_transient_provider(plan->seq_id, plan->archive_provider,
                plan->archive_n_vocab, plan->archive_request_epoch, plan->archive_provider_revision);
    } else if (plan->impl->type == COMMON_SPECULATIVE_TYPE_REPLAY_MEMO) {
        auto & replay=static_cast<common_speculative_impl_replay_memo &>(*plan->impl);
        replay.restore_provider(plan->seq_id,plan->replay_provider,plan->replay_scope,
                plan->replay_n_vocab,plan->replay_request_epoch,plan->replay_provider_revision,plan->payload);
    } else {
        GGML_ASSERT(plan->impl->set_state(plan->seq_id, plan->payload));
    }
}

void common_speculative_state_restore_plan_free(common_speculative_state_restore_plan * plan) {
    delete plan;
}

bool common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data) {
    std::unique_ptr<common_speculative_state_restore_plan,
            decltype(&common_speculative_state_restore_plan_free)> plan(
        common_speculative_prepare_state(spec, seq_id, data.data(), data.size()),
        common_speculative_state_restore_plan_free);
    if (!plan) {
        return false;
    }
    common_speculative_state_restore_plan_commit(plan.get());
    return true;
}

void common_speculative_print_stats(const common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    for (const auto & impl : spec->impls) {
        std::string str_perf;
        if (impl->gen_perf) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3) << impl->t_begin_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_draft_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_accept_us / 1000.0;
            str_perf = ", dur(b,g,a) = " + oss.str() + " ms";
        } else {
            str_perf = "";
        }

        std::string str_stats;
        if (impl->n_call_accept > 0) {
            const double mean =
                1.0 + (double) impl->n_acc_tokens / (double) impl->n_call_accept;
            std::ostringstream tmp;
            tmp << std::fixed << std::setprecision(3);
            for (size_t i = 0; i < impl->n_acc_tokens_per_pos.size(); ++i) {
                if (i > 0) {
                    tmp << ", ";
                }
                tmp << (double) impl->n_acc_tokens_per_pos[i] / (double) impl->n_call_accept;
            }
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << mean;
            str_stats = ", #mean acc len = " + oss.str() + ", #acc rate/pos = (" + tmp.str() + ")";
        }

        SPC_TRC("statistics %16s: #calls(b,g,a) = %4zu %6zu %6zu, #gen drafts = %6zu, #acc drafts = %5zu, #gen tokens = %6zu, #acc tokens = %5zu%s%s\n",
                common_speculative_type_to_str(impl->type).c_str(),
                impl->n_call_begin, impl->n_call_draft, impl->n_call_accept,
                impl->n_gen_drafts,
                impl->n_acc_drafts,
                impl->n_gen_tokens,
                impl->n_acc_tokens,
                str_stats.c_str(),
                str_perf.c_str());
    }
}

bool common_speculative_get_gate_stats(const common_speculative * spec, llama_seq_id seq_id,
        common_speculative_gate::gate_stats & out) {
    out = {};
    if (spec == nullptr || seq_id < 0) {
        return false;
    }
    // Only an implementation with an acceptance-adaptive gate overrides the
    // accessor; SSSD is the one that has it today.
    for (const auto & impl : spec->impls) {
        if (impl->type != COMMON_SPECULATIVE_TYPE_SSSD) {
            continue;
        }
        out = impl->gate_stats(seq_id);
        return true;
    }
    return false;
}

bool common_speculative_get_telemetry(const common_speculative * spec, common_speculative_telemetry & out) {
    out = {};
    if (spec == nullptr) {
        return false;
    }
    out.impls.reserve(spec->impls.size());
    for (const auto & impl : spec->impls) {
        common_speculative_impl_telemetry t;
        t.type          = common_speculative_type_to_str(impl->type);
        t.n_call_begin  = impl->n_call_begin;
        t.n_call_draft  = impl->n_call_draft;
        t.n_call_accept = impl->n_call_accept;
        t.n_gen_drafts  = impl->n_gen_drafts;
        t.n_acc_drafts  = impl->n_acc_drafts;
        t.n_gen_tokens  = impl->n_gen_tokens;
        t.n_acc_tokens  = impl->n_acc_tokens;
        t.t_begin_ms    = impl->t_begin_us / 1000.0;
        t.t_draft_ms    = impl->t_draft_us / 1000.0;
        t.t_accept_ms   = impl->t_accept_us / 1000.0;
        t.n_acc_tokens_per_pos = impl->n_acc_tokens_per_pos;
        if (impl->type == COMMON_SPECULATIVE_TYPE_SSSD) {
            const auto & sssd = static_cast<const common_speculative_impl_sssd &>(*impl);
            double ema_sum = 0.0;
            size_t total_corpus = 0;
            size_t total_rebuilds = 0;
            int64_t total_rebuild_us = 0;
            for (const auto & s : sssd.sinfos) {
                ema_sum += s.ema_accept;
                total_corpus += s.corpus.size();
                total_rebuilds += s.n_sa_rebuilds;
                total_rebuild_us += s.t_sa_rebuild_us;
            }
            t.ema_accept      = sssd.sinfos.empty() ? 0.5 : (ema_sum / double(sssd.sinfos.size()));
            t.corpus_tokens   = total_corpus;
            t.n_sa_rebuilds   = total_rebuilds;
            t.t_sa_rebuild_ms = total_rebuild_us / 1000.0;
        }
        out.impls.push_back(std::move(t));
    }
    return true;
}

bool common_speculative_get_knapspec_telemetry(
        const common_speculative * spec,
        llama_seq_id seq_id,
        common_speculative_knapspec_telemetry & out) {
    out = {};
    if (spec == nullptr) {
        return false;
    }
    for (const auto & impl : spec->impls) {
        if (impl->type != COMMON_SPECULATIVE_TYPE_KNAPSPEC) {
            continue;
        }
        const auto & ks = static_cast<const common_speculative_impl_knapspec &>(*impl);
        if (seq_id < 0 || size_t(seq_id) >= ks.sinfos.size()) {
            return false;
        }
        const auto & info = ks.sinfos[size_t(seq_id)];
        out.enabled               = true;
        out.draft_calls           = info.draft_calls;
        out.draft_tokens_proposed = info.draft_tokens;
        out.total_draft_ms        = info.total_draft_ms;
        out.active_plan           = info.plan;
        out.calibration_history   = info.history;
        return true;
    }
    return false;
}

bool common_speculative_knapspec_calibrate(
        common_speculative * spec,
        llama_seq_id seq_id,
        llama_pos start_pos,
        llama_token anchor_token) {
    if (spec == nullptr) {
        return false;
    }
    for (auto & impl : spec->impls) {
        if (impl->type == COMMON_SPECULATIVE_TYPE_KNAPSPEC) {
            return static_cast<common_speculative_impl_knapspec *>(impl.get())->calibrate_seq(
                    seq_id, start_pos, anchor_token);
        }
    }
    return false;
}
