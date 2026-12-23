#pragma once
// 1240 AXIOM first slice - hyperdimensional computing algebra.
//
// Knowledge is encoded as bipolar hypervectors (element-wise product = binding,
// majority = bundling, rotation = permutation). A fact is a key bound to a
// value: key = subject (x) relation, stored = key (x) object. A memory bundles
// many stored facts into one trace; recall unbinds the query key and cleans up
// against the known object vectors. Binding is its own inverse on bipolar
// vectors, so no matrix inverse is involved and the trace stays one vector of
// fixed size regardless of how many facts it holds.
//
// This slice is the encoder and the associative memory. Projecting the trace
// into a model's KV cache is the next slice.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace server_hdc {

using hypervector = std::vector<int8_t>; // bipolar: -1 or +1

struct config {
    size_t   dim  = 4096;
    uint64_t seed = 0x4158494f4dULL; // "AXIOM"
};

class encoder {
public:
    explicit encoder(config cfg = {});

    size_t dim() const { return cfg_.dim; }

    // Deterministic pseudo-random bipolar vector for a symbol.
    hypervector token(const std::string & text) const;

    static hypervector bind(const hypervector & a, const hypervector & b);
    static hypervector bundle(const hypervector & a, const hypervector & b);
    static hypervector permute(const hypervector & a, size_t shift);
    static double cosine(const hypervector & a, const hypervector & b);
    static hypervector unbind(const hypervector & memory, const hypervector & key) { return bind(memory, key); }

    // Projects a bipolar vector into a dense float space (KV-compatible). The
    // projection is a fixed pseudo-random sign matrix scaled by 1/sqrt(dim), so
    // it is deterministic, norm-preserving in expectation, and different seeds
    // give near-orthogonal spaces.
    static std::vector<float> project(const hypervector & vector, size_t out_dim, uint64_t seed);

private:
    config cfg_;
};

// 1240 second slice - KV injection plan. The projected trace becomes F16 KV
// row bytes and is admitted only for an F16 KV body. A quantized body (the
// deployment q8_0/q8_0) fails closed with the exact gate as the reason; the
// bytes are never produced for a body that cannot hold them.
struct kv_injection {
    std::vector<float> rows; // row values, n_tokens * row_values
    size_t n_tokens = 0;
    size_t row_values = 0;
    std::string body_gate; // empty when admitted
    bool admitted = false;
};
kv_injection plan_kv_injection(const std::vector<float> & projected, size_t n_tokens,
        size_t row_values, const std::string & kv_body_type);

// Associative key-value memory over one bundled trace.
class memory {
public:
    explicit memory(const encoder & enc) : enc_(enc) {}

    void add(const std::string & subject, const std::string & relation, const std::string & object);
    // Cleans the unbound object vector up against the stored objects. Returns
    // the best match, or an empty string when nothing is stored.
    std::string recall(const std::string & subject, const std::string & relation) const;

    size_t size() const { return objects_.size(); }
    // Sign of the accumulated superposition - the bundled trace.
    hypervector trace() const;

private:
    hypervector key(const std::string & subject, const std::string & relation) const;

    const encoder & enc_;
    // Integer accumulator: pairwise majority would dilute earlier facts, the
    // sum keeps every fact at full weight until the final sign.
    std::vector<int32_t> counts_;
    bool has_trace_ = false;
    std::vector<std::string> objects_;
};

} // namespace server_hdc
