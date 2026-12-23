// Hybrid restore fidelity: a PARTIAL_ONLY checkpoint of a hybrid/recurrent
// model must restore the exact sequence state. The Jacobi lookahead decodes a
// scratch window and rolls back through this path; an inexact restore there
// changes every later logit.
//
// The probes here do not run Jacobi: they save a checkpoint, decode one row,
// restore, and compare the same one-row probe from the saved state. The
// lookahead case at the end is the regression the server actually consumes.
#include "common.h"
#include "jacobi-lookahead.h"
#include "llama.h"
#include "llama-storage-workspace.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

void require(bool condition, const char * message) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] %s\n", message);
        std::exit(1);
    }
}

int32_t argmax(const float * values, int32_t n) {
    int32_t best = 0;
    for (int32_t i = 1; i < n; ++i) {
        if (values[i] > values[best]) best = i;
    }
    return best;
}

struct probe_stats {
    size_t n_diff  = 0;
    double max_abs = 0.0;
    int32_t ref_argmax = -1;
    int32_t got_argmax = -1;
};

probe_stats compare(const std::vector<float> & ref, const std::vector<float> & got) {
    probe_stats out;
    out.ref_argmax = argmax(ref.data(), (int32_t) ref.size());
    out.got_argmax = argmax(got.data(), (int32_t) got.size());
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = std::fabs(double(ref[i]) - double(got[i]));
        if (ref[i] != got[i]) ++out.n_diff;
        out.max_abs = std::max(out.max_abs, d);
    }
    return out;
}

probe_stats report(const char * label, const std::vector<float> & ref, const std::vector<float> & got) {
    const probe_stats s = compare(ref, got);
    std::printf("[MEASURED] %s: %zu/%zu logits differ, max |diff| = %.6g, argmax ref=%d got=%d%s\n",
            label, s.n_diff, ref.size(), s.max_abs, s.ref_argmax, s.got_argmax,
            s.ref_argmax != s.got_argmax ? " (ARGMAX FLIP)" : "");
    return s;
}

void require_exact(const char * label, const std::vector<float> & ref, const std::vector<float> & got) {
    const probe_stats s = report(label, ref, got);
    require(s.n_diff == 0, "the one-row probe after restore was not exact");
}

bool bytes_equal(const std::vector<uint8_t> & a, const std::vector<uint8_t> & b, size_t * first_diff) {
    if (a.size() != b.size()) {
        if (first_diff != nullptr) *first_diff = std::min(a.size(), b.size());
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) {
            if (first_diff != nullptr) *first_diff = i;
            return false;
        }
    }
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    require(argc == 2, "usage: test-hybrid-restore-fidelity <model.gguf>");

    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = []() {
        const char * ngl = std::getenv("HYBRID_TEST_NGL");
        return ngl != nullptr ? std::atoi(ngl) : 0;
    }();
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    require(model != nullptr, "failed to load the model");

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx   = 512;
    cp.n_batch = 64;
    cp.n_ubatch = 64;
    cp.n_threads       = 8;
    cp.n_threads_batch = 8;
    const bool q8_kv = []() {
        const char * v = std::getenv("HYBRID_TEST_Q8_KV");
        return v == nullptr || std::atoi(v) != 0;
    }();
    const bool fa = []() {
        const char * v = std::getenv("HYBRID_TEST_FA");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (q8_kv) {
        cp.type_k = GGML_TYPE_Q8_0;
        cp.type_v = GGML_TYPE_Q8_0;
    }
    if (fa) {
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }

    llama_context * ctx = llama_init_from_model(model, cp);
    if (ctx == nullptr && q8_kv && std::getenv("HYBRID_TEST_Q8_KV") == nullptr) {
        // Small fixture models can have a head size that q8_0 cannot divide;
        // the default falls back to f16 there, an explicit request does not.
        cp.type_k = GGML_TYPE_F16;
        cp.type_v = GGML_TYPE_F16;
        ctx = llama_init_from_model(model, cp);
        std::printf("[MEASURED] q8_0 KV unavailable for this model, using f16 KV\n");
    }
    require(ctx != nullptr, "failed to create the context");

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    const char * prompt = "Once upon a time there was a little girl named Lily who loved to";
    std::vector<llama_token> tokens;
    {
        const int32_t n = -llama_tokenize(vocab, prompt, (int32_t) strlen(prompt), nullptr, 0, true, true);
        require(n > 8, "tokenization failed");
        tokens.resize((size_t) n);
        require(llama_tokenize(vocab, prompt, (int32_t) strlen(prompt), tokens.data(), n, true, true) == n,
                "tokenization length mismatch");
    }

    {
        common_batch batch(ctx);
        for (size_t i = 0; i < tokens.size(); ++i) {
            const int32_t idx = batch.add(tokens[i], (llama_pos) i, 0, i + 1 == tokens.size());
            require(idx >= 0, "failed to add a prompt token");
        }
        require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "prompt decode failed");
    }

    const float * prompt_logits = llama_get_logits_ith(ctx, (int32_t) tokens.size() - 1);
    require(prompt_logits != nullptr, "no prompt logits");
    const llama_token first_generated = (llama_token) argmax(prompt_logits, n_vocab);
    const llama_pos prompt_end = (llama_pos) tokens.size();

    const llama_state_seq_flags partial_flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;

    auto save_state = [&](llama_state_seq_flags flags) {
        const auto ws = llama_storage::shared_workspace().snapshot();
        const size_t size = llama_state_seq_get_size_ext(ctx, 0, flags);
        std::printf("[MEASURED] workspace before save(flags=%d): reserved=%llu peak=%llu size=%zu\n",
                (int) flags, (unsigned long long) ws.reserved_bytes, (unsigned long long) ws.peak_reserved_bytes, size);
        std::vector<uint8_t> data(size);
        if (size == 0) {
            return data;
        }
        const size_t got = llama_state_seq_get_data_ext(ctx, data.data(), data.size(), 0, flags);
        require(got == size, "failed to save the sequence state");
        return data;
    };
    auto restore_state = [&](const std::vector<uint8_t> & data) {
        require(llama_state_seq_set_data_ext(ctx, data.data(), data.size(), 0, 0) == data.size(),
                "failed to restore the full sequence state");
    };
    auto restore_partial = [&](const std::vector<uint8_t> & data) {
        require(llama_state_seq_set_data_ext(ctx, data.data(), data.size(), 0, partial_flags) == data.size(),
                "failed to restore the partial sequence state");
    };
    auto decode_one = [&](llama_token token, llama_pos pos) {
        common_batch batch(ctx);
        batch.add(token, pos, 0, true);
        require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "probe decode failed");
        const float * out = llama_get_logits_ith(ctx, 0);
        require(out != nullptr, "no probe logits");
        return std::vector<float>(out, out + n_vocab);
    };
    auto rm_suffix = [&](llama_pos from) {
        return llama_memory_seq_rm(llama_get_memory(ctx), 0, from, -1);
    };

    std::printf("[MEASURED] config: q8_0 KV=%d flash attention=%d ngl=%d\n", (int) q8_kv, (int) fa, (int) mp.n_gpu_layers);

    // Reference: one-row probe from the untouched prompt state, then a full
    // restore so every case starts from the same place.
    const std::vector<uint8_t> full_state = save_state(0);
    const std::vector<float> reference = decode_one(first_generated, prompt_end);
    restore_state(full_state);
    require(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == prompt_end - 1, "full restore position mismatch");

    // 1. A partial checkpoint restored onto the state it was saved from must
    //    not change the next probe.
    const std::vector<uint8_t> partial_before = save_state(partial_flags);
    if (partial_before.empty()) {
        std::printf("[SKIP] the model has no partial checkpoint (not hybrid/recurrent)\n");
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 77;
    }
    restore_partial(partial_before);
    const std::vector<float> after_idempotent = decode_one(first_generated, prompt_end);
    require_exact("partial restore idempotent", reference, after_idempotent);
    restore_state(full_state);

    // 2. Probe row written after the checkpoint, then restored + removed.
    const std::vector<float> probe_row = decode_one(first_generated, prompt_end);
    require_exact("probe row vs reference", reference, probe_row);
    restore_partial(partial_before);
    require(rm_suffix(prompt_end), "suffix removal after a probe row was refused");
    const std::vector<float> after_row_rollback = decode_one(first_generated, prompt_end);
    require_exact("partial restore + suffix removal", reference, after_row_rollback);
    restore_state(full_state);

    // 3. Extent queries after consumer operations: seq_pos_max_any must agree
    //    with the conservative min whenever the sequence state is consistent.
    //    It differs only when a sub-cache keeps rows the other rewound, which
    //    is exactly the stale-rows defect class; the assertion below fails
    //    loudly if that ever happens again.
    {
        const std::vector<uint8_t> partial = save_state(partial_flags);
        {
            common_batch batch(ctx);
            for (int i = 0; i < 8; ++i) {
                batch.add(first_generated, prompt_end + i, 0, i == 7);
            }
            require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "scratch window decode failed");
        }
        require(llama_memory_seq_pos_max_any(llama_get_memory(ctx), 0) == prompt_end + 7,
                "seq_pos_max_any did not track the scratch window");
        restore_partial(partial);
        const llama_pos pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx), 0);
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx), 0);
        const llama_pos pos_any = llama_memory_seq_pos_max_any(llama_get_memory(ctx), 0);
        std::printf("[MEASURED] after partial restore: pos_min=%d pos_max(min)=%d pos_max_any=%d expected=%d\n",
                (int) pos_min, (int) pos_max, (int) pos_any, (int) (prompt_end - 1));
        require(pos_any == prompt_end - 1, "seq_pos_max_any disagrees with the restored extent");
        require(pos_max == pos_any, "sub-caches diverged after a partial restore");
        // the removal guard used by the probe/trim/checkpoint callers
        require(rm_suffix(prompt_end), "suffix removal after restore was refused");
        require(llama_memory_seq_pos_max_any(llama_get_memory(ctx), 0) == prompt_end - 1,
                "rows above the boundary survived removal");
        restore_state(full_state);
    }

    // 4. Checkpoint range capture (server preemption, compaction, decode and
    //    spec checkpoints record pos_min/pos_max of the live sequence): the
    //    recorded max must equal the exact extent after a restore.
    {
        const std::vector<uint8_t> partial = save_state(partial_flags);
        {
            common_batch batch(ctx);
            for (int i = 0; i < 4; ++i) {
                batch.add(first_generated, prompt_end + i, 0, i == 3);
            }
            require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "checkpoint scratch decode failed");
        }
        restore_partial(partial);
        const llama_pos ckpt_min = llama_memory_seq_pos_min(llama_get_memory(ctx), 0);
        const llama_pos ckpt_max = llama_memory_seq_pos_max_any(llama_get_memory(ctx), 0);
        std::printf("[MEASURED] checkpoint range after restore: [%d, %d] expected end %d\n",
                (int) ckpt_min, (int) ckpt_max, (int) (prompt_end - 1));
        require(ckpt_max == prompt_end - 1, "checkpoint range did not match the restored extent");
        require(rm_suffix(prompt_end), "checkpoint cleanup removal was refused");
        restore_state(full_state);
    }

    // 5. The shared suffix-rollback helper used by the speculative accept
    //    paths (SSSD replay and n-gram/mod replay both go through
    //    common_memory::seq_rm_suffix): it must never report APPLIED while
    //    rows remain above the planned start.
    {
        {
            common_batch batch(ctx);
            for (int i = 0; i < 6; ++i) {
                batch.add(first_generated, prompt_end + i, 0, i == 5);
            }
            require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "rollback scratch decode failed");
        }
        common_memory mem;
        mem.init(ctx);
        llama_pos planned = -1;
        const auto result = mem.seq_rm_suffix(0, prompt_end, [](llama_pos p0) { return p0; }, planned);
        const llama_pos after = llama_memory_seq_pos_max_any(llama_get_memory(ctx), 0);
        std::printf("[MEASURED] shared suffix rollback: result=%d planned_p0=%d pos_max_any_after=%d\n",
                (int) result, (int) planned, (int) after);
        require(result != COMMON_MEMORY_SEQ_RM_MUTATION_FAILED, "shared suffix rollback failed on hybrid memory");
        require(after < prompt_end, "shared suffix rollback left rows above the planned start");
        restore_state(full_state);
    }

    // 6. The real consumer path: a lookahead window decoded and rolled back.
    const std::vector<uint8_t> partial_pre_lookahead = save_state(partial_flags);
    jacobi_lookahead::config cfg;
    cfg.window    = 8;
    cfg.max_iters = 4;
    cfg.ngram_len = 4;
    const auto looked = jacobi_lookahead::run(ctx, 0, prompt_end, first_generated, cfg);
    std::printf("[MEASURED] lookahead: ran=%d iterations=%u error=%s\n",
            (int) looked.ran, looked.iterations, looked.error.c_str());
    require(looked.ran, "the lookahead did not run");
    const std::vector<uint8_t> partial_post_lookahead = save_state(partial_flags);
    size_t first_diff = 0;
    const bool same = bytes_equal(partial_pre_lookahead, partial_post_lookahead, &first_diff);
    std::printf("[MEASURED] partial checkpoint bytes: pre=%zu post=%zu equal=%d first_diff=%zu\n",
            partial_pre_lookahead.size(), partial_post_lookahead.size(), (int) same, first_diff);
    std::printf("[MEASURED] seq pos max after lookahead: %d (boundary %d-1)\n",
            (int) llama_memory_seq_pos_max(llama_get_memory(ctx), 0), (int) prompt_end);
    const std::vector<uint8_t> full_post_lookahead = save_state(0);
    size_t full_diff = 0;
    const bool full_same = bytes_equal(full_state, full_post_lookahead, &full_diff);
    std::printf("[MEASURED] full state bytes: pre=%zu post=%zu equal=%d first_diff=%zu\n",
            full_state.size(), full_post_lookahead.size(), (int) full_same, full_diff);
    require(full_same, "the lookahead rollback left rows in the sequence state");
    const std::vector<float> after_lookahead = decode_one(first_generated, prompt_end);
    require_exact("after lookahead rollback", reference, after_lookahead);
    restore_state(full_state);

    // 7. Manual replay of one lookahead iteration to isolate the residue.
    {
        const std::vector<uint8_t> base_full = save_state(0);
        const std::vector<uint8_t> base_partial = save_state(partial_flags);
        {
            common_batch batch(ctx);
            for (int i = 0; i < 8; ++i) {
                batch.add(first_generated, prompt_end + i, 0, i == 7);
            }
            require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "scratch window decode failed");
        }
        const std::vector<uint8_t> after_scratch = save_state(0);
        std::printf("[MEASURED] full state after scratch window: delta=%zu bytes\n",
                after_scratch.size() - base_full.size());
        restore_partial(base_partial);
        require(rm_suffix(prompt_end), "manual suffix removal was refused");
        const std::vector<uint8_t> after_replay = save_state(0);
        size_t replay_diff = 0;
        const bool replay_same = bytes_equal(base_full, after_replay, &replay_diff);
        std::printf("[MEASURED] full state after manual replay: pre=%zu post=%zu equal=%d first_diff=%zu\n",
                base_full.size(), after_replay.size(), (int) replay_same, replay_diff);
        require(replay_same, "the manual scratch window replay was not exact");
        restore_state(base_full);
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    std::printf("[PASS] hybrid restore fidelity probes completed\n");
    return 0;
}
