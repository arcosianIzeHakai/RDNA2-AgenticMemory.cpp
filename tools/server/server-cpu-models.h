#pragma once

#include "nlohmann/json.hpp"

#include <memory>
#include <functional>
#include <string>
#include <vector>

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
    bool rerank(const std::string & query, const std::vector<std::string> & documents,
                std::vector<float> & scores, std::string * error = nullptr);
    bool generate(const std::string & prompt, const std::string & source,
                  std::string & output, size_t max_tokens = 256, std::string * error = nullptr);
    // Evidence-scored work must not silently truncate the prompt or source.
    bool generate_exact_input(const std::string & prompt, const std::string & source,
                  std::string & output, size_t max_tokens = 256, std::string * error = nullptr,
                  const std::function<bool()> & should_stop = {}, size_t * generated_tokens = nullptr);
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
