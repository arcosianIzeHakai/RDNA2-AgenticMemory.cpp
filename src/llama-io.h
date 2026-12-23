#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

struct ggml_tensor;

// A parsed payload can remain in its pinned input file until commit. Other
// readers keep the historical owned-host representation through the defaults.
struct llama_io_read_payload {
    size_t size = 0;
    size_t file_offset = 0;
    const void * owner = nullptr;
    std::shared_ptr<std::vector<uint8_t>> host;
};

class llama_io_write_i {
public:
    llama_io_write_i() = default;
    virtual ~llama_io_write_i() = default;

    virtual void write(const void * src, size_t size) = 0;
    virtual void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) = 0;

    // bytes written so far
    virtual size_t n_bytes() = 0;

    void write_string(const std::string & str);
};

class llama_io_read_i {
public:
    llama_io_read_i() = default;
    virtual ~llama_io_read_i() = default;

    virtual void read(void * dst, size_t size) = 0;
    virtual void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) = 0;

    // State restore is a transaction. Tensor writes and publication callbacks
    // are prepared while the frame is parsed, then made visible only after the
    // complete frame has validated. Destruction without commit cancels them.
    virtual void stage_tensor_set(ggml_tensor * tensor, const void * src, size_t offset, size_t size) = 0;
    virtual void stage_tensor_clear(ggml_tensor * tensor, size_t offset, size_t size) = 0;
    virtual void on_commit(std::function<void()> callback) = 0;
    virtual void commit() = 0;
    virtual void cancel() = 0;
    virtual void discard() { cancel(); }

    // bytes read so far
    virtual size_t n_bytes() = 0;

    void read_string(std::string & str);

    // Appended virtuals preserve the indices of the existing internal API.
    virtual llama_io_read_payload read_payload(size_t size) {
        llama_io_read_payload result;
        result.size = size;
        result.host = std::make_shared<std::vector<uint8_t>>(size);
        read(result.host->data(), size);
        return result;
    }
    virtual void stage_tensor_payload(ggml_tensor * tensor, const llama_io_read_payload & payload,
            size_t source_offset, size_t offset, size_t size) {
        if (!payload.host || source_offset > payload.size || size > payload.size - source_offset) {
            throw std::runtime_error("invalid deferred tensor payload");
        }
        stage_tensor_set(tensor, payload.host->data() + source_offset, offset, size);
    }

    // Reserve ADDITIONAL temporary restore metadata before allocating clones,
    // maps or descriptors. Storage readers hold all tickets until commit/abort.
    // Other in-memory readers preserve their existing allocation policy.
    // The base does not treat model-resident state as an I/O workspace pool.
    virtual void reserve_metadata(size_t bytes) { (void) bytes; }
};
