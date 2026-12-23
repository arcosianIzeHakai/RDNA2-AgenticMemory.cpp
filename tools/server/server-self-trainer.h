#pragma once
// 1215 Idle self-training - the trainer core (model-free half).
//
// The idle loop in the runtime hub already collects verified trajectories,
// exports a dataset and hands it to a trainer hook. This module is a real
// trainer for that hook: it turns the runtime's own recorded signals into
// bounded training pairs, fits a small deterministic model (linear logistic or
// one tanh hidden layer) with backprop, and produces versioned weights that
// serialize, load and validate exactly. Applying the weights to a model stays
// with the GPU lane.

#include "nlohmann/json.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace server_self_trainer {

struct config {
    size_t   features      = 6;
    size_t   hidden        = 0; // 0 = linear (logistic), >0 = one tanh hidden layer
    size_t   epochs        = 200;
    float    learning_rate = 0.1f;
    float    weight_decay  = 1e-4f;
    uint64_t seed          = 1215;
    size_t   max_pairs     = 4096;
};

// One recorded runtime signal: a tool-call outcome, speculative acceptance or
// a context-eviction decision.
struct signal {
    std::string kind;      // "tool_call" | "acceptance" | "eviction"
    bool        outcome    = false; // success / accepted / kept
    double      first      = 0.0;   // drafted tokens | rows offered | attention mass
    double      second     = 0.0;   // accepted tokens | rows kept | budget
};

struct training_pair {
    std::vector<float> features;
    float       target = 0.0f;
    std::string key;
    std::string source;
};

struct collection {
    std::vector<training_pair> pairs;
    size_t filtered   = 0; // unknown kind, non-finite values or empty key
    size_t duplicates = 0; // same key seen again (the last outcome wins)
};

// Encodes the signals (kind one-hot, bounded ratios, outcome as the target) and
// deduplicates by key. Deterministic and bounded by config::max_pairs.
collection collect_pairs(const std::vector<signal> & signals, const config & cfg = {});

struct weights {
    size_t features = 0;
    size_t hidden   = 0;
    std::vector<float> w1; // [hidden, features] when hidden > 0, else empty
    std::vector<float> b1; // [hidden] when hidden > 0, else empty
    std::vector<float> w2; // [hidden] or [features]
    float  b2      = 0.0f;
    size_t examples = 0;
    uint64_t seed  = 0;
};

float forward(const weights & w, const std::vector<float> & features);
double loss(const weights & w, const std::vector<training_pair> & pairs);

// Full-batch Adam. With no pairs it returns the seeded initialization
// (examples = 0, empty epoch loss); the loss sequence is appended when asked.
weights train(const std::vector<training_pair> & pairs, const config & cfg = {},
        std::vector<double> * epoch_loss = nullptr);

// Versioned JSON serialization: schema "self_trainer_weights_v1". Floats
// round-trip exactly (JSON doubles hold every float value).
std::string serialize(const weights & w);
bool deserialize(const std::string & raw, weights & out, std::string & error);

// Bounded file helpers for the load/validate path.
bool save(const std::string & path, const weights & w, std::string & error);
bool load(const std::string & path, weights & out, std::string & error);

// Trains from the runtime's verified ShareGPT-style JSONL export (one pair per
// verified row, the text lengths as features, the verified outcome as the
// target), writes the versioned weights to `adapter_out` atomically (a temp
// file renamed only on success) and fills `report` (pair counts, epochs,
// initial/final loss, weight hash). No verified row is a refusal, and a
// failure leaves no adapter behind.
bool train_dataset(const std::string & dataset_path, const std::string & adapter_out,
        const config & cfg, nlohmann::json & report, std::string & error);

} // namespace server_self_trainer
