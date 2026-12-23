#ifdef NDEBUG
#undef NDEBUG
#endif

#include "ggml.h"
#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

// CPU-only prototype for a restricted vocabulary projection. It compares the
// full Q4_K head to a compact tensor made by copying selected packed Q4_K rows,
// then scatters those results back to their original vocabulary IDs. It does
// not exercise the production graph and does not qualify the normal
// grammar_first=false sampling path.

static std::string token_marker(llama_token id) {
    return "<[" + std::to_string(id) + "]>";
}

static std::vector<llama_token> choose_tokens(const llama_vocab * vocab, size_t count) {
    std::vector<llama_token> out;
    for (llama_token id = 0; id < llama_vocab_n_tokens(vocab) && out.size() < count; ++id) {
        if (llama_vocab_is_eog(vocab, id)) continue;
        char piece[64];
        if (llama_token_to_piece(vocab, id, piece, sizeof(piece), 0, true) <= 0) continue;
        out.push_back(id);
    }
    assert(out.size() == count);
    return out;
}

static llama_token sample_grammar_first(const llama_vocab * vocab, const std::string & grammar,
        const std::vector<float> & logits, uint32_t seed) {
    llama_sampler * grmr = llama_sampler_init_grammar(vocab, grammar.c_str(), "root");
    assert(grmr);
    llama_sampler_chain_params params = llama_sampler_chain_default_params();
    llama_sampler * chain = llama_sampler_chain_init(params);
    assert(chain);
    llama_sampler_chain_add(chain, llama_sampler_init_top_k(4));
    llama_sampler_chain_add(chain, llama_sampler_init_top_p(0.92f, 1));
    llama_sampler_chain_add(chain, llama_sampler_init_temp(0.73f));
    llama_sampler_chain_add(chain, llama_sampler_init_dist(seed));

    std::vector<llama_token_data> candidates;
    candidates.reserve(logits.size());
    for (size_t i = 0; i < logits.size(); ++i) {
        candidates.push_back({llama_token(i), logits[i], 0.0f});
    }
    llama_token_data_array array = { candidates.data(), candidates.size(), -1, false };

    // This is the relevant grammar_first=true ordering in common_sampler_sample:
    // grammar mask first, then the ordinary sampler chain. Both paths retain
    // dense vocabulary IDs and use the same seed and sampler order.
    llama_sampler_apply(grmr, &array);
    llama_sampler_apply(chain, &array);
    assert(array.selected >= 0 && size_t(array.selected) < array.size);
    const llama_token selected = array.data[array.selected].id;
    llama_sampler_free(grmr);
    llama_sampler_free(chain);
    return selected;
}

int main(int argc, char ** argv) {
    assert(argc == 2 && "usage: test-lm-head-slice <vocab-only-gguf>");
    ggml_backend_load_all();
    llama_backend_init();

    auto model_params = llama_model_default_params();
    model_params.vocab_only = true;
    model_params.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], model_params);
    assert(model);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const size_t n_vocab = llama_vocab_n_tokens(vocab);
    const std::vector<llama_token> selected_ids = choose_tokens(vocab, 6);

    constexpr int64_t k = 256; // One complete Q4_K block per output row.
    assert(n_vocab > selected_ids.size());
    const size_t row_bytes = ggml_row_size(GGML_TYPE_Q4_K, k);

    std::mt19937 rng(0x51cedu);
    std::uniform_real_distribution<float> wdist(-0.20f, 0.20f);
    std::uniform_real_distribution<float> xdist(-0.25f, 0.25f);
    std::vector<float> weights(k * n_vocab);
    std::vector<float> activation(k);
    for (float & v : weights) v = wdist(rng);
    for (float & v : activation) v = xdist(rng);

    std::vector<uint8_t> packed_weights(n_vocab * row_bytes);
    const size_t quantized_bytes = ggml_quantize_chunk(GGML_TYPE_Q4_K, weights.data(),
            packed_weights.data(), 0, n_vocab, k, nullptr);
    assert(quantized_bytes == packed_weights.size());

    std::vector<uint8_t> packed_selected(selected_ids.size() * row_bytes);
    for (size_t i = 0; i < selected_ids.size(); ++i) {
        const size_t id = size_t(selected_ids[i]);
        assert(id < n_vocab);
        std::memcpy(packed_selected.data() + i * row_bytes,
                packed_weights.data() + id * row_bytes, row_bytes);
    }

    ggml_init_params init = { 64u * 1024u * 1024u, nullptr, true };
    ggml_context * ctx = ggml_init(init);
    assert(ctx);
    ggml_tensor * head = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, k, n_vocab);
    ggml_tensor * head_selected = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, k, selected_ids.size());
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
    ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, selected_ids.size());
    ggml_tensor * rows_f32 = ggml_get_rows(ctx, head, ids);
    ggml_tensor * full_logits = ggml_mul_mat(ctx, head, x);
    ggml_tensor * packed_logits = ggml_mul_mat(ctx, head_selected, x);
    ggml_tensor * get_rows_logits = ggml_mul_mat(ctx, rows_f32, x);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, full_logits);
    ggml_build_forward_expand(graph, packed_logits);
    ggml_build_forward_expand(graph, get_rows_logits);

    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    assert(backend);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buffer);
    ggml_backend_tensor_set(head, packed_weights.data(), 0, packed_weights.size());
    ggml_backend_tensor_set(head_selected, packed_selected.data(), 0, packed_selected.size());
    ggml_backend_tensor_set(x, activation.data(), 0, activation.size() * sizeof(float));
    std::vector<int32_t> ids_i32;
    ids_i32.reserve(selected_ids.size());
    for (llama_token id : selected_ids) ids_i32.push_back(int32_t(id));
    ggml_backend_tensor_set(ids, ids_i32.data(), 0, ids_i32.size() * sizeof(int32_t));

    const ggml_status compute_status = ggml_backend_graph_compute(backend, graph);
    assert(compute_status == GGML_STATUS_SUCCESS);
    std::vector<float> full(n_vocab), compact(selected_ids.size()), generic_get_rows(selected_ids.size());
    ggml_backend_tensor_get(full_logits, full.data(), 0, full.size() * sizeof(float));
    ggml_backend_tensor_get(packed_logits, compact.data(), 0, compact.size() * sizeof(float));
    ggml_backend_tensor_get(get_rows_logits, generic_get_rows.data(), 0, generic_get_rows.size() * sizeof(float));

    std::vector<float> restricted(n_vocab, -std::numeric_limits<float>::infinity());
    float max_packed_abs_error = 0.0f;
    float max_get_rows_abs_error = 0.0f;
    for (size_t i = 0; i < selected_ids.size(); ++i) {
        const size_t id = size_t(selected_ids[i]);
        restricted[id] = compact[i];
        max_packed_abs_error = std::max(max_packed_abs_error, std::fabs(compact[i] - full[id]));
        max_get_rows_abs_error = std::max(max_get_rows_abs_error, std::fabs(generic_get_rows[i] - full[id]));
    }

    // Packed-row selection preserves the original quantized values and matmul
    // arithmetic. The generic GET_ROWS path dequantizes selected rows to F32;
    // report its error rather than treating it as an exact replacement.
    assert(max_packed_abs_error == 0.0f);
    for (llama_token id : selected_ids) {
        assert(restricted[size_t(id)] == full[size_t(id)]);
    }
    for (size_t i = 0; i < n_vocab; ++i) {
        if (std::find(selected_ids.begin(), selected_ids.end(), llama_token(i)) == selected_ids.end()) {
            assert(std::isinf(restricted[i]) && restricted[i] < 0.0f);
        }
    }

    std::string grammar = "root ::= ";
    for (size_t i = 0; i < selected_ids.size(); ++i) {
        if (i) grammar += " | ";
        grammar += token_marker(selected_ids[i]);
    }
    for (uint32_t seed = 1; seed <= 32; ++seed) {
        const llama_token full_sample = sample_grammar_first(vocab, grammar, full, 0x1ee7u + seed);
        const llama_token restricted_sample = sample_grammar_first(vocab, grammar, restricted, 0x1ee7u + seed);
        assert(full_sample == restricted_sample);
        assert(std::find(selected_ids.begin(), selected_ids.end(), full_sample) != selected_ids.end());
    }

    std::fprintf(stderr,
            "PASS restricted Q4_K head component: vocab=%zu rows=%zu packed_max_abs_error=%.9g generic_get_rows_max_abs_error=%.9g seeded_grammar_first_samples=32\n",
            n_vocab, selected_ids.size(), max_packed_abs_error, max_get_rows_abs_error);

    ggml_backend_buffer_free(buffer);
    ggml_backend_free(backend);
    ggml_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
