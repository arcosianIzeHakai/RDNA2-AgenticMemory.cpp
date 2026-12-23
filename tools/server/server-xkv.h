#pragma once
// 1119 Cross-Layer KV Sharing (xKV).
//
// The sharing-plan and callback math moved to src/llama-xkv.{h,cpp} so the KV
// cache can consume it. This header stays as the server-side entry point and
// keeps the reference consumer: the shared K/V store with per-layer views and
// the exact-softmax attention reader.

#include "../../src/llama-xkv.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace server_xkv {

struct kv_row {
    std::vector<float> k;
    std::vector<float> v;
};

// One K/V buffer per group; layers hold views into their group's buffer.
class shared_kv_store {
public:
    bool init(const plan & sharing, size_t head_dim, std::string * error = nullptr);
    // Appends a row to a group buffer (the producer layer writes once for the
    // whole group).
    bool append(size_t group, const std::vector<float> & k, const std::vector<float> & v,
            std::string * error = nullptr);

    // The group's rows as seen by a member layer (nullptr when uninitialized or
    // the layer is outside the plan).
    const std::vector<kv_row> * view(size_t layer) const;
    size_t group_rows(size_t group) const;
    size_t group_size(size_t group) const;
    size_t head_dim() const { return head_dim_; }
    size_t groups() const { return buffers_.size(); }
    size_t layers() const { return group_of_.size(); }

    // Bytes actually held (one buffer per group) versus what a per-layer cache
    // would hold for the same rows (every member keeps its own copy).
    size_t shared_bytes() const;
    size_t per_layer_bytes() const;

private:
    size_t head_dim_ = 0;
    std::vector<size_t> group_of_;
    std::vector<std::vector<kv_row>> buffers_;
};

// Exact softmax attention for one query over a row set. weights, when given,
// receive the normalized softmax weights (row-major, one per row).
std::vector<float> attention(const std::vector<kv_row> & rows, const std::vector<float> & query,
        std::vector<float> * weights = nullptr);

// A member layer attends over its group's shared K/V - the reader consumes the
// shared buffer directly and the softmax weighting is preserved.
bool attend(const shared_kv_store & store, size_t layer, const std::vector<float> & query,
        std::vector<float> & out, std::vector<float> * weights = nullptr,
        std::string * error = nullptr);

} // namespace server_xkv
