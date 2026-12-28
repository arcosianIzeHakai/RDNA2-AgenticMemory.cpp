#pragma once

#include "nlohmann/json.hpp"

#include <memory>
#include <functional>
#include <string>
#include <vector>

struct llama_sampler;
struct llama_token_data;

namespace server_cpu_models {

// Independent, lazy-loaded CPU-only helpers. These models never share the
// primary model's context, KV state, device placement, or preset.
class CpuModelWorkers {
public:
    CpuModelWorkers();
    ~CpuModelWorkers();

    CpuModelWorkers(const CpuModelWorkers &) = delete;
    CpuModelWorkers & operator=(const CpuModelWorkers &) = delete;

    bool embed(const std::string & text, std::vector<float> & out, std::string * error = nullptr);
    // 9.13 - embed and capture the loaded-model identity atomically (same
    // lock hold), so callers can bind the vector to its true space and can
    // detect a model switch mid-batch instead of mixing vectors.
    bool embed_with_identity(const std::string & text, std::vector<float> & out,
                             std::string & identity_out, std::string * error = nullptr);
    bool rerank(const std::string & query, const std::vector<std::string> & documents,
                std::vector<float> & scores, std::string * error = nullptr);
    // 9.14 - coverage record for one generation: which byte ranges of the
    // complete source were actually processed. `complete` is true only when
    // every byte was processed (single pass or chunked); a failure that
    // processed only part of the source reports complete=false with the
    // ranges that did run, never a silent truncation-as-success.
    struct generation_coverage {
        bool   complete = false;
        size_t source_bytes = 0;
        size_t processed_bytes = 0;
        std::vector<std::pair<size_t, size_t>> ranges; // [begin, end) byte ranges
    };

    // Sampling profile for the small-reasoning helper. The Qwen3-0.6B
    // reason model runs temp 0.6 / top_p 0.95 / top_k 20 / min_p 0 /
    // presence_penalty 1.5; every other model keeps the existing greedy
    // defaults. Selected purely from the model path/id (no model load).
    struct reasoning_sampling_profile {
        bool    qwen3_06b = false;
        float   temperature = 0.0f;
        float   top_p = 0.0f;
        float   min_p = 0.0f;
        int32_t top_k = 0;
        float   presence_penalty = 0.0f;
    };
    static reasoning_sampling_profile reasoning_sampling_profile_for(const std::string & model_path_or_id);
    // fix17-review item 1: sampler-chain construction factored out of the
    // generation pass so it is unit-testable without a model. The Qwen
    // profile chain ends in a dist (terminal) sampler — llama_sampler_sample
    // asserts on a chain with no terminal selector; the greedy profile is
    // unchanged. Returns a chain owned by the caller (llama_sampler_free),
    // or nullptr on allocation failure.
    static llama_sampler * make_reason_sampler(const reasoning_sampling_profile & profile,
                                               int32_t vocab_size, uint32_t seed);

    bool generate(const std::string & prompt, const std::string & source,
                  std::string & output, size_t max_tokens = 256, std::string * error = nullptr,
                  generation_coverage * coverage = nullptr);
    // Evidence-scored work must not silently truncate the prompt or source:
    // either the whole input runs in one exact pass, or the call fails with
    // an incomplete coverage record.
    bool generate_exact_input(const std::string & prompt, const std::string & source,
                  std::string & output, size_t max_tokens = 256, std::string * error = nullptr,
                  const std::function<bool()> & should_stop = {}, size_t * generated_tokens = nullptr,
                  generation_coverage * coverage = nullptr);
    bool prepare_small_reasoning(std::string * error = nullptr);

    // Client-independent control of the CPU helper slots. `slot` is one of
    // "embed", "rank" or "reason". configure() unloads the slot first (it
    // takes the slot mutex, so an in-flight call finishes) and then assigns
    // the path and an id derived from the file stem. load() creates the
    // context with the slot's proper parameters. unload() frees the context
    // and model and resets the slot state. None of these ever touch the
    // primary model or place work on the GPU.
    bool configure(const std::string & slot, const std::string & path, std::string * error = nullptr);
    bool load(const std::string & slot, std::string * error = nullptr);
    bool unload(const std::string & slot);
    // Every *.gguf under the models directory (recursive, sorted by path,
    // {path, bytes}, at most 500 entries).
    nlohmann::json available_models() const;

    nlohmann::json status() const;
    std::string embedding_model_id() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace server_cpu_models
