#pragma once
// 1264 Document-to-adapter hypernetworks.
//
// A small deterministic hypernetwork maps a document embedding to a low-rank
// adapter delta (the LoRA pair B [rank, doc_dim] and A [out_dim, rank], with
// delta W = scale * A B). The document becomes a weight delta instead of
// prompt text. The first slice was the architecture and its invariants; this
// slice trains the mapping on real text documents with a deterministic
// gradient-descent loop and evaluates it on held-out documents.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace server_hypernet {

struct config {
    size_t   doc_dim = 64;
    size_t   hidden  = 128;
    size_t   rank    = 8;
    size_t   out_dim = 64;
    uint64_t seed    = 11;
};

struct adapter_delta {
    std::vector<float> b; // [rank, doc_dim], row major
    std::vector<float> a; // [out_dim, rank], row major
    float scale = 1.0f;
};

// Deterministic hashed bag-of-words embedding of a document: lowercase
// alphanumeric tokens, signed feature hashing into doc_dim buckets, log term
// frequency, L2 normalized. An empty document is the zero vector.
std::vector<float> document_embedding(const std::string & text, size_t doc_dim = 64);

struct training_config {
    size_t   epochs        = 120;
    float    learning_rate = 0.02f;
    float    weight_decay  = 1e-4f;
    uint64_t seed          = 11; // drives the Adam moment order only; weights come from cfg.seed
};

struct training_report {
    double initial_loss = 0.0;
    double final_loss   = 0.0;
    std::vector<double> epoch_loss;
    bool   converged    = false; // final_loss < initial_loss and every value finite
};

class adapter_hypernet {
public:
    explicit adapter_hypernet(config cfg = {});

    const config & shape() const { return cfg_; }

    // Deterministic for a given document; the zero document maps to the zero
    // delta (no biases in this slice).
    adapter_delta generate(const std::vector<float> & document) const;

    // Materializes delta W [out_dim, doc_dim] = scale * A B.
    std::vector<float> materialize(const adapter_delta & delta) const;

    // The adapter's representation contribution for one document: delta W d.
    std::vector<float> apply(const std::vector<float> & document) const;

    // Squared mapping error || apply(document) - target ||^2.
    double mapping_error(const std::vector<float> & document, const std::vector<float> & target) const;

    // Trains w1/w2/w3 with full-batch Adam on
    //   0.5 || apply(d) - target ||^2 + weight_decay/2 * ||w||^2
    // over the given documents; deterministic for a seed.
    training_report train(const std::vector<std::vector<float>> & documents,
            const std::vector<std::vector<float>> & targets,
            const training_config & cfg = {});

    // Flat copy of w1, w2, w3 (a determinism receipt).
    std::vector<float> parameters() const;

private:
    config cfg_;
    std::vector<float> w1_; // [hidden, doc_dim]
    std::vector<float> w2_; // [out_dim * rank, hidden]
    std::vector<float> w3_; // [rank * doc_dim, hidden]
};

} // namespace server_hypernet
