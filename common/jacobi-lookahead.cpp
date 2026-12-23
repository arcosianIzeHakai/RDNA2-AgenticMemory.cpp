#include "jacobi-lookahead.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace jacobi_lookahead {

namespace {

int32_t argmax(const float * values, int32_t n) {
    int32_t best = 0;
    float best_value = values[0];
    for (int32_t i = 1; i < n; ++i) {
        if (values[i] > best_value) {
            best_value = values[i];
            best = i;
        }
    }
    return best;
}

// Removes the scratch KV entries written at [start_pos, ...) for this sequence.
// On hybrid/recurrent models without arbitrary range removal, restores the
// saved PARTIAL_ONLY checkpoint first so recurrent cell positions rewind and
// attention KV range removal succeeds.
bool rollback(llama_context * ctx, llama_seq_id seq_id, llama_pos start_pos,
        const std::vector<uint8_t> * partial_ckpt) {
    auto * mem = llama_get_memory(ctx);
    if (mem == nullptr) {
        return false;
    }
    if (partial_ckpt != nullptr && !partial_ckpt->empty()) {
        const size_t restored = llama_state_seq_set_data_ext(
                ctx, partial_ckpt->data(), partial_ckpt->size(), seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        if (restored != partial_ckpt->size()) {
            return false;
        }
    }
    // No seq_pos_max shortcut here: on hybrid memory it is the min over the
    // sub-caches, so after the partial restore rewound the recurrent cache the
    // attention cache can still hold rows beyond start_pos. seq_rm succeeds
    // when no row is in range, so always let it decide.
    return llama_memory_seq_rm(mem, seq_id, start_pos, -1);
}

// Owns one batch for the duration of a decode.
struct batch_guard {
    llama_batch_ext * batch;

    explicit batch_guard(llama_context * ctx) : batch(llama_batch_ext_init(ctx)) {}
    ~batch_guard() {
        if (batch != nullptr) {
            llama_batch_ext_free(batch);
        }
    }
    batch_guard(const batch_guard &) = delete;
    batch_guard & operator=(const batch_guard &) = delete;

    llama_batch_ext * get() const { return batch; }
};

} // namespace

result run(llama_context * ctx,
           llama_seq_id  seq_id,
           llama_pos     start_pos,
           int32_t       anchor,
           const config & cfg) {
    result out;
    if (ctx == nullptr || start_pos < 0) {
        out.error = "invalid context or start position";
        return out;
    }
    if (cfg.window < 2 || cfg.max_iters < 1 || cfg.ngram_len < 1) {
        out.error = "invalid lookahead configuration";
        return out;
    }

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    const uint32_t W = cfg.window;

    auto * mem = llama_get_memory(ctx);
    if (mem == nullptr) {
        out.error = "missing sequence memory";
        return out;
    }
    const auto cap = llama_memory_get_seq_rm_capability(mem);
    std::vector<uint8_t> partial_ckpt;
    if (!cap.arbitrary_ranges) {
        const size_t ckpt_sz = llama_state_seq_get_size_ext(ctx, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        if (ckpt_sz == 0) {
            out.error = "hybrid/recurrent partial checkpoint unavailable for lookahead rollback";
            return out;
        }
        partial_ckpt.resize(ckpt_sz);
        const size_t got = llama_state_seq_get_data_ext(
                ctx, partial_ckpt.data(), partial_ckpt.size(), seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        if (got == 0) {
            out.error = "failed capturing partial checkpoint for lookahead rollback";
            return out;
        }
        partial_ckpt.resize(got);
    }

    // Initial guess: the anchor repeated across the window.
    std::vector<int32_t> window(W, anchor);

    try {
        for (uint32_t iteration = 0; iteration < cfg.max_iters; ++iteration) {
            // Decode the whole window in one pass.
            batch_guard batch(ctx);
            if (batch.get() == nullptr) {
                out.error = "failed to create a lookahead batch";
                break;
            }
            for (uint32_t i = 0; i < W; ++i) {
                const int32_t idx = llama_batch_ext_add_token(batch.get(), seq_id, window[i]);
                if (idx < 0) {
                    out.error = "failed to add a lookahead token";
                    break;
                }
                const llama_pos pos[4] = { start_pos + (llama_pos) i, start_pos + (llama_pos) i,
                                          start_pos + (llama_pos) i, 0 };
                llama_batch_ext_set_pos(batch.get(), idx, pos);
                llama_batch_ext_set_output_logits(batch.get(), idx, i + 1 < W);
            }
            if (!out.error.empty()) {
                break;
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                out.error = "lookahead decode failed";
                break;
            }

            // Harvest n-grams from the current window.
            for (size_t s = 0; s + cfg.ngram_len < window.size(); ++s) {
                std::vector<int32_t> key(window.begin() + (std::ptrdiff_t) s,
                                         window.begin() + (std::ptrdiff_t) (s + cfg.ngram_len));
                std::vector<int32_t> cont(window.begin() + (std::ptrdiff_t) (s + cfg.ngram_len),
                                          window.end());
                if (out.pool.size() < cfg.max_pool || out.pool.count(key) != 0) {
                    out.pool[std::move(key)] = std::move(cont);
                }
            }

            // Jacobi update: each position takes the prediction of its
            // predecessor. Position 0 is the anchor and never changes.
            std::vector<int32_t> next = window;
            bool changed = false;
            for (uint32_t i = 0; i + 1 < W; ++i) {
                const float * logits = llama_get_logits_ith(ctx, (int32_t) i);
                if (logits == nullptr) {
                    continue;
                }
                const int32_t predicted = argmax(logits, n_vocab);
                if (next[i + 1] != predicted) {
                    next[i + 1] = predicted;
                    changed = true;
                }
            }
            window.swap(next);
            out.iterations = iteration + 1;

            // The next iteration overwrites the same positions.
            if (!rollback(ctx, seq_id, start_pos, partial_ckpt.empty() ? nullptr : &partial_ckpt)) {
                out.error = "lookahead rollback refused by sequence memory";
                break;
            }
            if (!changed) {
                out.converged = true;
                break;
            }
        }
        out.fixed_point = window;
    } catch (const std::exception & e) {
        out.error = e.what();
    } catch (...) {
        out.error = "unknown lookahead failure";
    }

    // Always leave the context exactly at the prompt boundary.
    if (!rollback(ctx, seq_id, start_pos, partial_ckpt.empty() ? nullptr : &partial_ckpt)) {
        if (out.error.empty()) {
            out.error = "final lookahead rollback refused by sequence memory";
        }
    }
    out.ran = out.error.empty();
    out.ngrams_collected = (uint32_t) out.pool.size();
    return out;
}

} // namespace jacobi_lookahead


