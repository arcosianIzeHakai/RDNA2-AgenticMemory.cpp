#pragma once

#include "llama-io.h"
#include "llama-storage-stream.h"
#include "llama-state-stream.h"
#include "llama-io-file.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace llama_storage_adapter_detail {
using register_fn=llama_storage::staging_register_callback;
using unregister_fn=llama_storage::staging_unregister_callback;
static bool staging_pin_enabled() noexcept {
    const char * value=std::getenv("GGML_STORAGE_PIN_STAGING");
    return !(value && value[0]=='0' && value[1]=='\0');
}
static bool staging_callbacks(ggml_tensor * tensor,register_fn & reg,unregister_fn & unreg) {
    if (!tensor || !staging_pin_enabled()) return false;
    auto * backing=tensor; while (backing->view_src) backing=backing->view_src;
    if (!backing->buffer || ggml_backend_buffer_is_host(backing->buffer)) return false;
    auto * buft=ggml_backend_buffer_get_type(backing->buffer);
    auto * device=buft?ggml_backend_buft_get_device(buft):nullptr;
    auto * backend=device?ggml_backend_dev_backend_reg(device):nullptr;
    if (!backend) return false;
    reg=reinterpret_cast<register_fn>(ggml_backend_reg_get_proc_address(backend,"ggml_backend_register_storage_buffer"));
    unreg=reinterpret_cast<unregister_fn>(ggml_backend_reg_get_proc_address(backend,"ggml_backend_unregister_storage_buffer"));
    return reg && unreg;
}
}

// Metadata and tensor exports feed the same bounded generation. The engine
// owns its aligned buffers until both I/O and integrity workers release them.
struct llama_storage_export_stats {
    uint64_t host_bytes = 0, device_bytes = 0, unknown_bytes = 0;
    double host_ms = 0, device_ms = 0, unknown_ms = 0;
};

class llama_io_write_storage final : public llama_io_write_i {
public:
    static constexpr size_t metadata_capacity = 64 * 1024;
    explicit llama_io_write_storage(llama_storage::write_sink & writer) : writer(writer) {
        metadata_ticket = llama_storage::shared_workspace().try_acquire(metadata_capacity + 256);
        if (!metadata_ticket) { throw std::runtime_error("storage-stream metadata write workspace is busy"); }
        metadata.resize(metadata_capacity);
    }
    // Deliberately no destructor flush: failed serialization must not enqueue
    // extra output. The producer explicitly finishes after ALL frame appendices.
    void finish_metadata() {
        try {
            if (failed) {
                throw std::runtime_error("storage-stream metadata writer failed" +
                    (error_text.empty() ? std::string() : ": " + error_text));
            }
            if (!finished) { flush_metadata(); finished = true; }
        } catch (const std::exception & e) {
            failed = true;
            if (error_text.empty()) error_text = e.what();
            throw;
        } catch (...) {
            failed = true;
            if (error_text.empty()) error_text = "unknown storage-stream metadata error";
            throw;
        }
    }

    void write(const void * source, size_t bytes) override {
        try {
            check_open(); check_count(bytes);
            if (bytes != 0) {
                if (!source) { throw std::runtime_error("null storage-stream source"); }
                if (bytes >= metadata_capacity) {
                    flush_metadata(); writer.append(source, bytes);
                } else {
                    if (bytes > metadata_capacity - buffered) { flush_metadata(); }
                    std::memcpy(metadata.data() + buffered, source, bytes); buffered += bytes;
                    if (buffered == metadata_capacity) { flush_metadata(); }
                }
                written += bytes;
            }
        } catch (const std::exception & e) {
            failed = true;
            if (error_text.empty()) error_text = e.what();
            throw;
        } catch (...) {
            failed = true;
            if (error_text.empty()) error_text = "unknown storage-stream write error";
            throw;
        }
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t bytes) override {
        try {
        check_open();
        if (!tensor || offset > ggml_nbytes(tensor) || bytes > ggml_nbytes(tensor) - offset) {
            throw std::runtime_error("storage-stream tensor range exceeds allocation");
        }
        check_count(bytes);
        llama_storage_adapter_detail::register_fn pin_register=nullptr;llama_storage_adapter_detail::unregister_fn pin_unregister=nullptr;
        if (llama_storage_adapter_detail::staging_callbacks(tensor,pin_register,pin_unregister)) writer.pin_staging(pin_register,pin_unregister);
        flush_metadata();
        if (bytes && tensor != previous_tensor) {
            writer.begin_segment();
            previous_tensor = tensor;
        }
        size_t done = 0;
        while (done < bytes) {
            const auto buffer = writer.acquire_buffer();
            if (!buffer.data || !buffer.capacity) {
                throw std::runtime_error("storage-stream exporter received no buffer");
            }
            const size_t count = std::min(buffer.capacity, bytes - done);
            auto * backing = tensor;
            while (backing->view_src) backing = backing->view_src;
            const bool known = backing->buffer != nullptr;
            const bool host = known && ggml_backend_buffer_is_host(backing->buffer);
            const auto start = std::chrono::steady_clock::now();
            ggml_backend_tensor_get(tensor, buffer.data, offset + done, count);
            const double elapsed = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now() - start).count();
            if (!known) { exported.unknown_bytes += count;exported.unknown_ms += elapsed; }
            else if (host) { exported.host_bytes += count;exported.host_ms += elapsed; }
            else { exported.device_bytes += count;exported.device_ms += elapsed; }
            writer.commit_buffer(count);
            done += count;
            written += count;
        }
        } catch (const std::exception & e) {
            failed = true;
            if (error_text.empty()) error_text = e.what();
            throw;
        } catch (...) {
            failed = true;
            if (error_text.empty()) error_text = "unknown storage-stream tensor error";
            throw;
        }
    }

    size_t n_bytes() override { return written; }
    const llama_storage_export_stats & export_stats() const noexcept { return exported; }
    const std::string & last_error() const noexcept { return error_text; }

private:
    void check_open() const {
        if (failed || finished) { throw std::runtime_error("storage-stream metadata writer is closed or failed"); }
    }
    void flush_metadata() {
        if (buffered) { writer.append(metadata.data(), buffered); buffered = 0; }
    }
    void check_count(size_t bytes) const {
        if (bytes > std::numeric_limits<size_t>::max() - written) {
            throw std::runtime_error("storage-stream byte counter overflow");
        }
    }
    llama_storage::write_sink & writer;
    const ggml_tensor * previous_tensor = nullptr;
    llama_storage::workspace_ticket metadata_ticket;
    std::vector<unsigned char> metadata;
    std::string error_text;
    size_t buffered = 0;
    bool failed = false, finished = false;
    size_t written = 0;
    llama_storage_export_stats exported;
};

// A verified logical view over the framed storage generation. Early payload
// copies are allowed ONLY for a caller-certified, exclusively owned empty
// physical epoch. Its metadata stays unpublished until commit. Other epochs
// retain the checked two-pass file reader and report that slower fallback.
class llama_io_read_storage final : public llama_io_read_i {
public:
    llama_io_read_storage(std::shared_ptr<llama_storage::verified_reader> source,
            const std::string & path, bool private_empty, uint64_t begin = 0,
            uint64_t length = llama_storage::unknown_logical_bytes)
        : source(std::move(source)), cursor(begin), origin(begin), private_empty(private_empty) {
        if (!this->source || begin > this->source->logical_size()) {
            throw std::runtime_error("invalid storage-stream restore view");
        }
        limit = this->source->logical_size();
        if (length != llama_storage::unknown_logical_bytes) {
            if (length > limit - begin) {
                throw std::runtime_error("storage-stream restore view exceeds source");
            }
            limit = begin + length;
        }
        // Covers this reader's bounded callback/ticket bookkeeping. The legacy
        // fallback additionally needs its existing descriptor/transfer/spool
        // allowance; model metadata clones reserve separate ADDITIONAL tickets.
        control = llama_storage::shared_workspace().try_acquire(
                private_empty ? 1024 * 1024 : 42ull * 1024 * 1024);
        if (!control) {
            throw std::runtime_error("storage-stream restore workspace is busy");
        }
        callbacks.reserve(4096);
        metadata.reserve(4096);
        if (!private_empty) {
            this->source->verify_all();
            legacy = std::make_unique<llama_io_read_file>(this->source, path.c_str(), size_t(begin));
            legacy->reserve_bounded_metadata();
        } else {
            cache_ticket = llama_storage::shared_workspace().try_acquire(metadata_capacity + 256);
            if (!cache_ticket) { throw std::runtime_error("storage-stream metadata read workspace is busy"); }
            cache.resize(metadata_capacity);
            this->source->prefetch_view_begin(origin, limit);
        }
    }

    ~llama_io_read_storage() override { cancel(); }

    void read(void * destination, size_t bytes) override {
        check_range(bytes);
        if (bytes && !destination) {
            throw std::runtime_error("null storage-stream restore destination");
        }
        if (bytes) {
            if (legacy) {
                elapsed_scope timed(source_access_ms);
                legacy->read(destination, bytes);
            } else if (bytes >= metadata_capacity) {
                cache_valid = 0;
                elapsed_scope timed(source_access_ms);
                source->read_at(cursor, destination, bytes);
            } else {
                const uint64_t line_begin = cursor - cursor % metadata_capacity;
                // Subtraction before addition also bounds a line at UINT64_MAX.
                const uint64_t line_end = line_begin + std::min<uint64_t>(metadata_capacity, limit - line_begin);
                if (bytes > line_end - cursor) {
                    // A scalar crossing a line/leaf boundary uses exactly its
                    // requested range, rather than enlarging either refill.
                    cache_valid = 0;
                    elapsed_scope timed(source_access_ms);
                    source->read_at(cursor, destination, bytes);
                } else {
                if (cursor < cache_begin || cursor - cache_begin > cache_valid ||
                        bytes > cache_valid - size_t(cursor - cache_begin)) {
                    cache_valid = 0;
                    const uint64_t begin = std::max(origin, line_begin);
                    const size_t count = size_t(line_end - begin);
                    {
                        elapsed_scope timed(source_access_ms);
                        source->read_at(begin, cache.data(), count);
                    }
                    // Publish cache coverage only after the complete refill has
                    // authenticated. No engine buffer/pointer escapes read_at.
                    cache_begin = begin; cache_valid = count;
                }
                // Hits deliberately avoid the engine/error mutex and clocks.
                // The next <=64KiB refill/payload visit/publication check still
                // observes cancellation; cached bytes never publish an epoch.
                std::memcpy(destination, cache.data() + size_t(cursor - cache_begin), bytes);
                }
            }
        }
        cursor += bytes;
    }

    llama_io_read_payload read_payload(size_t bytes) override {
        check_range(bytes);
        if (++payloads > 65536) {
            throw std::runtime_error("storage-stream restore payload limit");
        }
        cache_valid = 0; // A cursor-only jump must not imply cache coverage.
        if (legacy) {
            auto result = legacy->read_payload(bytes);
            cursor += bytes;
            return result;
        }
        const size_t offset = size_t(cursor);
        cursor += bytes;
        return {bytes, offset, this, {}};
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t bytes) override {
        const auto payload = read_payload(bytes);
        stage_tensor_payload(tensor, payload, 0, offset, bytes);
    }

    void stage_tensor_payload(ggml_tensor * tensor, const llama_io_read_payload & payload,
            size_t source_offset, size_t offset, size_t bytes) override {
        check_active();
        tensor_range(tensor, offset, bytes);
        if (source_offset > payload.size || bytes > payload.size - source_offset) {
            throw std::runtime_error("storage-stream restore slice exceeds payload");
        }
        if (legacy) {
            legacy->stage_tensor_payload(tensor, payload, source_offset, offset, bytes);
            return;
        }
        if (payload.owner != this || payload.file_offset < origin ||
                payload.file_offset > limit || payload.size > limit - payload.file_offset) {
            throw std::runtime_error("storage-stream restore payload has the wrong owner/range");
        }
        const uint64_t start = payload.file_offset + source_offset;
        if (bytes) { llama_storage_adapter_detail::register_fn pin_register=nullptr;llama_storage_adapter_detail::unregister_fn pin_unregister=nullptr;
            if (llama_storage_adapter_detail::staging_callbacks(tensor,pin_register,pin_unregister)) source->pin_staging(pin_register,pin_unregister); }
        dirty_private = dirty_private || bytes != 0;
        elapsed_scope timed(source_access_ms);
        source->visit_verified_sequential(start, bytes, origin, limit, [&](uint64_t at, const unsigned char * data, size_t count) {
            if (at < start || at - start > bytes || count > bytes - size_t(at - start)) {
                throw std::runtime_error("storage-stream verified consumer range changed");
            }
            elapsed_scope copied(tensor_copy_ms);
            ggml_backend_tensor_set(tensor, data, offset + size_t(at - start), count);
            tensor_copy_bytes += count;
        });
    }

    void stage_tensor_set(ggml_tensor * tensor, const void * data, size_t offset, size_t bytes) override {
        check_active();
        tensor_range(tensor, offset, bytes);
        if (bytes && !data) {
            throw std::runtime_error("null storage-stream prepared tensor payload");
        }
        if (legacy) {
            legacy->stage_tensor_set(tensor, data, offset, bytes);
        } else if (bytes) {
            dirty_private = true;
            elapsed_scope timed(source_access_ms);
            elapsed_scope copied(tensor_copy_ms);
            ggml_backend_tensor_set(tensor, data, offset, bytes);
            tensor_copy_bytes += bytes;
        }
    }

    void stage_tensor_clear(ggml_tensor * tensor, size_t offset, size_t bytes) override {
        check_active();
        tensor_range(tensor, offset, bytes);
        if (legacy) {
            legacy->stage_tensor_clear(tensor, offset, bytes);
        } else if (bytes) {
            dirty_private = true;
            elapsed_scope timed(source_access_ms);
            ggml_backend_tensor_memset(tensor, 0, offset, bytes);
        }
    }

    void reserve_metadata(size_t bytes) override {
        check_active();
        if (!bytes) {
            return;
        }
        if (metadata.size() == metadata.capacity()) {
            throw std::runtime_error("storage-stream metadata reservation limit");
        }
        auto ticket = llama_storage::shared_workspace().try_acquire(bytes);
        if (!ticket) {
            throw std::runtime_error("storage-stream metadata exceeds shared workspace");
        }
        metadata.push_back(std::move(ticket));
    }

    void on_commit(std::function<void()> callback) override {
        check_active();
        if (legacy) {
            legacy->on_commit(std::move(callback));
        } else {
            if (callbacks.size() == callbacks.capacity()) {
                throw std::runtime_error("storage-stream restore callback limit");
            }
            callbacks.push_back(std::move(callback));
        }
    }

    void prepare_publication() {
        check_active();
        if (publication_ready) {
            return;
        }
        source->verify_all();
        publication_ready = true;
    }

    void commit() override {
        check_active();
        // ALL target/draft/checkpoint plans must pass prepare_publication
        // before the first logical publication. The private path has no I/O,
        // hashing, allocation or cancellation point left between callbacks.
        if (!publication_ready) {
            throw std::runtime_error("storage-stream publication was not prepared");
        }
        if (legacy) {
            legacy->commit();
        } else {
            for (auto & callback : callbacks) {
                callback();
            }
        }
        committed = true;
        callbacks.clear();
        metadata.clear();
    }

    void cancel() override {
        cancelled = true;
        cache_valid = 0;
        if (legacy) {
            legacy->cancel();
        }
        callbacks.clear();
        metadata.clear();
        // Shared target/draft readers survive a successful first publication.
        // On abort, drain before the owner clears dirty unpublished tensors.
        if (!committed && source) {
            source->cancel_and_drain();
        }
    }

    size_t n_bytes() override { return size_t(cursor - origin); }
    bool has_private_writes() const noexcept { return dirty_private; }
    llama_storage_restore_stats measured(double prepare_ms) const noexcept {
        return {prepare_ms,std::max(0.0,prepare_ms-source_access_ms),source_access_ms,tensor_copy_ms,tensor_copy_bytes};
    }

private:
    struct elapsed_scope {
        double & value;
        std::chrono::steady_clock::time_point start=std::chrono::steady_clock::now();
        explicit elapsed_scope(double & value) : value(value) {}
        ~elapsed_scope() { value+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count(); }
    };
    void check_range(size_t bytes) const {
        check_active();
        if (cursor < origin || cursor > limit || bytes > limit - cursor) {
            throw std::runtime_error("storage-stream restore exceeds logical source");
        }
    }
    void check_active() const {
        if (cancelled) { throw std::runtime_error("storage-stream restore view is cancelled"); }
    }
    static void tensor_range(ggml_tensor * tensor, size_t offset, size_t bytes) {
        if (!tensor || offset > ggml_nbytes(tensor) || bytes > ggml_nbytes(tensor) - offset) {
            throw std::runtime_error("storage-stream restore exceeds tensor allocation");
        }
    }
    std::shared_ptr<llama_storage::verified_reader> source;
    uint64_t cursor = 0, origin = 0, limit = 0;
    bool private_empty = false, committed = false, dirty_private = false, publication_ready = false;
    llama_storage::workspace_ticket control;
    static constexpr size_t metadata_capacity = 64 * 1024;
    // Ticket precedes storage so the reservation survives buffer destruction.
    llama_storage::workspace_ticket cache_ticket;
    std::vector<unsigned char> cache;
    uint64_t cache_begin = 0;
    size_t cache_valid = 0;
    bool cancelled = false;
    std::vector<llama_storage::workspace_ticket> metadata;
    std::vector<std::function<void()>> callbacks;
    std::unique_ptr<llama_io_read_file> legacy;
    size_t payloads = 0;
    double source_access_ms = 0, tensor_copy_ms = 0;
    uint64_t tensor_copy_bytes = 0;
};
