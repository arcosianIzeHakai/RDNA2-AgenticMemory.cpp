// Verify shared speculative rows against independently evaluated branches.
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <memory>
#include <vector>

namespace {

constexpr llama_token parent_token = 25;
constexpr llama_token left_token = 26;
constexpr llama_token right_token = 27;
constexpr llama_token continuation_token = 28;

void require(bool ok, const char * reason) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", reason);
        std::exit(1);
    }
}

struct batch_scope {
    llama_batch value;

    batch_scope(int rows, int sequences) : value(llama_batch_init(rows, 0, sequences)) {}
    ~batch_scope() { llama_batch_free(value); }
    batch_scope(const batch_scope &) = delete;
    batch_scope & operator=(const batch_scope &) = delete;

    void add(llama_token token, llama_pos position, std::initializer_list<llama_seq_id> sequences) {
        const int row = value.n_tokens++;
        value.token[row] = token;
        value.pos[row] = position;
        value.logits[row] = 1;
        value.n_seq_id[row] = static_cast<int32_t>(sequences.size());
        std::copy(sequences.begin(), sequences.end(), value.seq_id[row]);
    }
};

using context_ptr = std::unique_ptr<llama_context, decltype(&llama_free)>;

context_ptr context(llama_model * model, int sequences) {
    auto settings = llama_context_default_params();
    settings.n_ctx = 128;
    settings.n_batch = 32;
    settings.n_ubatch = 32;
    settings.n_seq_max = sequences;
    settings.n_threads = 2;
    settings.n_threads_batch = 2;
    settings.kv_unified = true;
    settings.offload_kqv = false;
    settings.op_offload = false;
    settings.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    settings.type_k = GGML_TYPE_Q8_0;
    settings.type_v = GGML_TYPE_Q8_0;
    return context_ptr(llama_init_from_model(model, settings), llama_free);
}

std::vector<float> row(llama_context * ctx, int index, int vocab_size) {
    const float * logits = llama_get_logits_ith(ctx, index);
    require(logits != nullptr, "missing logits");
    return {logits, logits + vocab_size};
}

float max_error(const std::vector<float> & reference, const std::vector<float> & observed) {
    float error = 0.0f;
    for (size_t i = 0; i < reference.size(); ++i) {
        require(std::isfinite(reference[i]) && std::isfinite(observed[i]), "nonfinite logits");
        error = std::max(error, std::fabs(reference[i] - observed[i]));
    }
    return error;
}

} // namespace

int main(int argc, char ** argv) {
    require(argc == 2, "provide a dense causal fixture GGUF");
    llama_backend_init();
    auto settings = llama_model_default_params();
    settings.n_gpu_layers = 0;
    const std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(argv[1], settings), llama_model_free);
    require(model != nullptr, "failed to load the model");
    require(!llama_model_is_recurrent(model.get()) && !llama_model_is_hybrid(model.get()),
            "only models with full attention are supported by this fixture");
    const int vocab_size = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    require(vocab_size > continuation_token, "fixture vocabulary too small");

    auto tree = context(model.get(), 3);
    require(tree != nullptr, "failed to initialize tree context");
    batch_scope prefix(3, 1);
    prefix.add(1, 0, {0});
    prefix.add(12, 1, {0});
    prefix.add(22, 2, {0});
    require(llama_decode(tree.get(), prefix.value) == 0, "prefill failed");

    const auto memory = llama_get_memory(tree.get());
    require(memory != nullptr, "missing cache");
    llama_memory_seq_cp(memory, 0, 1, -1, -1);
    llama_memory_seq_cp(memory, 0, 2, -1, -1);
    batch_scope proposed(3, 2);
    proposed.add(parent_token, 3, {1, 2});
    proposed.add(left_token, 4, {1});
    proposed.add(right_token, 4, {2});
    require(llama_decode(tree.get(), proposed.value) == 0, "batched tree verification failed");
    const auto parent = row(tree.get(), 0, vocab_size);
    const auto left = row(tree.get(), 1, vocab_size);
    const auto right = row(tree.get(), 2, vocab_size);

    float maximum = 0.0f;
    for (const llama_token leaf : {left_token, right_token}) {
        auto oracle = context(model.get(), 3);
        require(oracle != nullptr, "failed to initialize independent context");
        require(llama_decode(oracle.get(), prefix.value) == 0, "independent branch prefill failed");
        batch_scope branch(2, 1);
        branch.add(parent_token, 3, {0});
        branch.add(leaf, 4, {0});
        require(llama_decode(oracle.get(), branch.value) == 0, "independent branch decode failed");
        const float parent_error = max_error(row(oracle.get(), 0, vocab_size), parent);
        const float leaf_error = max_error(row(oracle.get(), 1, vocab_size), leaf == left_token ? left : right);
        std::printf("leaf=%d parent_error=%.9g leaf_error=%.9g\n", leaf, parent_error, leaf_error);
        maximum = std::max({maximum, parent_error, leaf_error});
    }

    require(llama_memory_seq_pos_max(memory, 0) == 2, "draft modified the committed sequence");
    require(llama_memory_seq_rm(memory, 2, -1, -1), "failed to discard right branch");
    llama_memory_seq_cp(memory, 1, 0, 3, -1);
    require(llama_memory_seq_rm(memory, 1, -1, -1), "failed to discard selected scratch sequence");
    require(llama_memory_seq_pos_max(memory, 0) == 4 && llama_memory_seq_pos_max(memory, 1) < 0 &&
            llama_memory_seq_pos_max(memory, 2) < 0, "branch publication or cleanup left the wrong extent");

    batch_scope continuation(1, 1);
    continuation.add(continuation_token, 5, {0});
    require(llama_decode(tree.get(), continuation.value) == 0, "committed branch could not continue");
    auto oracle = context(model.get(), 3);
    require(oracle != nullptr, "failed to initialize continuation oracle");
    require(llama_decode(oracle.get(), prefix.value) == 0, "independent continuation prefill failed");
    batch_scope chosen(2, 1);
    chosen.add(parent_token, 3, {0});
    chosen.add(left_token, 4, {0});
    require(llama_decode(oracle.get(), chosen.value) == 0, "independent draft decode failed");
    require(llama_decode(oracle.get(), continuation.value) == 0, "independent continuation failed");
    const float continuation_error = max_error(row(oracle.get(), 0, vocab_size), row(tree.get(), 0, vocab_size));
    std::printf("continuation_error=%.9g\n", continuation_error);
    maximum = std::max(maximum, continuation_error);
    std::printf("tree_rows=3 independent_branch_rows=4 max_abs_logit_error=%.9g\n", maximum);
    require(maximum <= 2e-3f, "shared tree rows differ from independent evaluation");
    return 0;
}
