#pragma once

#include "llama-io.h"
#include "llama-mmap.h"
#include "llama-storage-stream.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <limits>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#else
#include <unistd.h>
#endif

namespace llama_file_stream {
constexpr size_t chunk_bytes = 8 * 1024 * 1024;
constexpr size_t descriptor_bytes = 32 * 1024 * 1024;
constexpr size_t max_payloads = 65536;
inline void check_ram() {
#if defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    // Match server-auto-ssd::ram_reserve (512 MiB emergency physical floor)
    // so bounded 8 MiB streaming on 16 GB Windows hosts does not abort at 2 GiB.
    if (!GlobalMemoryStatusEx(&status) || status.ullAvailPhys < 512ull * 1024 * 1024) {
        throw std::runtime_error("SSD state streaming stopped to preserve free system RAM");
    }
#endif
}
inline void tensor_range(ggml_tensor * tensor, size_t offset, size_t size) {
    if (!tensor || offset > ggml_nbytes(tensor) || size > ggml_nbytes(tensor) - offset) {
        throw std::runtime_error("SSD state tensor range exceeds allocation");
    }
}
}

class llama_io_write_file : public llama_io_write_i {
public:
    explicit llama_io_write_file(llama_file * f) : file(f) {}
    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        size_written += size;
#if defined(_WIN32)
        // Bound dirty Windows file-cache buildup independently of the host
        // transfer buffer. Metadata writes share this byte-counted cadence.
        if (size_written - size_flushed >= 32 * 1024 * 1024) {
            if (!FlushFileBuffers(reinterpret_cast<HANDLE>(_get_osfhandle(file->file_id())))) {
                throw std::runtime_error("SSD state periodic flush failed");
            }
            size_flushed = size_written;
            llama_file_stream::check_ram();
        }
#endif
    }
    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        llama_file_stream::tensor_range(tensor, offset, size);
        temp_buffer.resize(std::min(size, llama_file_stream::chunk_bytes));
        for (size_t done = 0; done < size;) {
            llama_file_stream::check_ram();
            const size_t count = std::min(temp_buffer.size(), size - done);
            ggml_backend_tensor_get(tensor, temp_buffer.data(), offset + done, count);
            write(temp_buffer.data(), count);
            done += count;
        }
    }
    size_t n_bytes() override { return size_written; }
private:
    llama_file * file;
    size_t size_written = 0;
    size_t size_flushed = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_read_file : public llama_io_read_i {
public:
    llama_io_read_file(llama_file * f, const char * path) : file(f), source_path(path), original_size(f->size()) {
#if defined(_WIN32)
        // Keep the exact input generation open and deny writes/deletion between
        // parse and commit. Compare handle identities to close the open race.
        source_pin = CreateFileW(std::filesystem::u8path(source_path).c_str(), GENERIC_READ,
                FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (source_pin == INVALID_HANDLE_VALUE) {
            throw std::runtime_error("cannot pin SSD state against concurrent writes");
        }
        BY_HANDLE_FILE_INFORMATION left{}, right{};
        if (!GetFileInformationByHandle(source_pin, &left) ||
                !GetFileInformationByHandle(reinterpret_cast<HANDLE>(_get_osfhandle(file->file_id())), &right) ||
                left.dwVolumeSerialNumber != right.dwVolumeSerialNumber ||
                left.nFileIndexHigh != right.nFileIndexHigh || left.nFileIndexLow != right.nFileIndexLow) {
            CloseHandle(source_pin);
            source_pin = INVALID_HANDLE_VALUE;
            throw std::runtime_error("SSD state generation changed while opening");
        }
#endif
    }
    // Authenticated logical sources can span immutable prefix-chain packs.
    // Retain the exact same deferred tensor/metadata publication contract;
    // never reinterpret their manifest or pack path as a flat native state.
    llama_io_read_file(std::shared_ptr<llama_storage::verified_reader> source,
            const char * path, size_t begin) : file(nullptr), source_path(path),
            original_size(source ? size_t(source->logical_size()) : 0),
            verified_source(std::move(source)), source_cursor(begin) {
        if (!verified_source || begin > original_size ||
                verified_source->logical_size() > std::numeric_limits<size_t>::max()) {
            throw std::runtime_error("invalid deferred logical SSD source");
        }
    }
    ~llama_io_read_file() {
        cancel();
        if (spool) { std::fclose(spool); }
#if defined(_WIN32)
        if (source_pin != INVALID_HANDLE_VALUE) { CloseHandle(source_pin); }
#endif
    }
    // Storage callers first reserve their fixed shared-workspace allowance.
    // Preallocation avoids old+new descriptor arrays overlapping during growth
    // beyond that allowance. Ordinary slot readers keep their existing policy.
    void reserve_bounded_metadata() {
        rinfos.reserve(llama_file_stream::descriptor_bytes / sizeof(read_info));
        callbacks.reserve(4096);
    }
    void read(void * dst, size_t size) override {
        checked_source_range(tell_source(), size);
        if (verified_source) {
            verified_source->read_at(source_cursor, dst, size);
            source_cursor += size;
        } else {
            file->read_raw(dst, size);
        }
        size_read += size;
    }
    llama_io_read_payload read_payload(size_t size) override {
        if (++payload_count > llama_file_stream::max_payloads) {
            throw std::runtime_error("SSD state deferred-payload metadata limit");
        }
        const size_t start = tell_source();
        checked_source_range(start, size);
        seek_source(start + size);
        size_read += size;
        return {size, start, this, {}};
    }
    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        const auto payload = read_payload(size);
        stage_tensor_payload(tensor, payload, 0, offset, size);
    }
    void stage_tensor_payload(ggml_tensor * tensor, const llama_io_read_payload & payload,
            size_t source_offset, size_t offset, size_t size) override {
        if (source_offset > payload.size || size > payload.size - source_offset) {
            throw std::runtime_error("SSD state deferred-payload slice exceeds source");
        }
        if (payload.owner != this) {
            llama_io_read_i::stage_tensor_payload(tensor, payload, source_offset, offset, size);
            return;
        }
        checked_source_range(payload.file_offset, payload.size);
        enqueue({tensor, size, offset, payload.file_offset + source_offset, false, false});
    }
    void stage_tensor_set(ggml_tensor * tensor, const void * src, size_t offset, size_t size) override {
        llama_file_stream::tensor_range(tensor, offset, size);
        if (!size) { return; }
        open_spool();
        if (size > std::numeric_limits<size_t>::max() - spool_bytes ||
                std::fwrite(src, 1, size, spool) != size) {
            throw std::runtime_error("SSD state owned-payload staging failed");
        }
        enqueue({tensor, size, offset, spool_bytes, true, false});
        spool_bytes += size;
    }
    void stage_tensor_clear(ggml_tensor * tensor, size_t offset, size_t size) override {
        enqueue({tensor, size, offset, 0, false, true});
    }
    void on_commit(std::function<void()> callback) override {
        if (callbacks.size() >= 4096) { throw std::runtime_error("SSD state callback metadata limit"); }
        callbacks.push_back(std::move(callback));
    }
    void commit() override {
        const size_t end = tell_source();
        if (verified_source) {
            if (verified_source->logical_size() != original_size) {
                throw std::runtime_error("SSD logical state size changed before commit");
            }
            verified_source->verify_all();
        } else {
            file->seek(0, SEEK_END);
            if (file->tell() != original_size) { throw std::runtime_error("SSD state size changed before commit"); }
            file->seek(end, SEEK_SET);
        }
        std::unique_ptr<llama_file> staged;
        if (spool) {
            if (std::fflush(spool) != 0) { throw std::runtime_error("SSD state spool flush failed"); }
            staged = std::make_unique<llama_file>(spool);
        }
        std::vector<uint8_t> transfer;
        if (!verified_source || spool) { transfer.resize(llama_file_stream::chunk_bytes); }
        try {
            for (const auto & info : rinfos) {
                if (info.clear) {
                    llama_file_stream::check_ram();
                    ggml_backend_tensor_memset(info.tensor, 0, info.offset, info.size);
                    continue;
                }
                if (verified_source && !info.spool) {
                    verified_source->visit_verified(info.file_offset, info.size,
                            [&](uint64_t at, const unsigned char * data, size_t count) {
                        if (at < info.file_offset || at - info.file_offset > info.size ||
                                count > info.size - size_t(at - info.file_offset)) {
                            throw std::runtime_error("deferred SSD source consumer range changed");
                        }
                        llama_file_stream::check_ram();
                        ggml_backend_tensor_set(info.tensor, data,
                                info.offset + size_t(at - info.file_offset), count);
                    });
                    continue;
                }
                auto * input = info.spool ? staged.get() : file;
                input->seek(info.file_offset, SEEK_SET);
                for (size_t done = 0; done < info.size;) {
                    llama_file_stream::check_ram();
                    const size_t count = std::min(transfer.size(), info.size - done);
                    input->read_raw(transfer.data(), count);
                    ggml_backend_tensor_set(info.tensor, transfer.data(), info.offset + done, count);
                    done += count;
                }
            }
            seek_source(end);
            for (auto & callback : callbacks) { callback(); }
            cancel();
        } catch (...) {
            seek_source(end);
            throw;
        }
    }
    void cancel() override { rinfos.clear(); callbacks.clear(); }
    size_t n_bytes() override { return size_read; }
private:
    size_t tell_source() const { return verified_source ? source_cursor : file->tell(); }
    void seek_source(size_t at) {
        if (verified_source) { source_cursor = at; }
        else { file->seek(at, SEEK_SET); }
    }
    struct read_info {
        ggml_tensor * tensor;
        size_t size;
        size_t offset;
        size_t file_offset;
        bool spool;
        bool clear;
    };
    void checked_source_range(size_t start, size_t size) const {
        if (start > original_size || size > original_size - start) {
            throw std::runtime_error("SSD state payload exceeds file length");
        }
    }
    void enqueue(read_info info) {
        llama_file_stream::tensor_range(info.tensor, info.offset, info.size);
        if (!info.size) { return; }
        if (!rinfos.empty()) {
            auto & last = rinfos.back();
            if (last.tensor == info.tensor && last.clear == info.clear && last.spool == info.spool &&
                    last.offset + last.size == info.offset &&
                    (info.clear || last.file_offset + last.size == info.file_offset)) {
                last.size += info.size;
                return;
            }
        }
        const size_t maximum = llama_file_stream::descriptor_bytes / sizeof(read_info);
        if (rinfos.size() >= maximum) { throw std::runtime_error("SSD state transfer metadata limit"); }
        if (rinfos.size() == rinfos.capacity()) {
            rinfos.reserve(std::min(maximum, std::max<size_t>(256, rinfos.capacity() * 2)));
        }
        rinfos.push_back(info);
    }
    void open_spool() {
        if (spool) { return; }
        static std::atomic<uint64_t> sequence{0};
        const auto directory = std::filesystem::u8path(source_path).parent_path();
#if defined(_WIN32)
        for (unsigned attempt = 0; attempt < 16 && !spool; ++attempt) {
            const auto name = ".llama-restore-stage-" + std::to_string(GetCurrentProcessId()) + "-" +
                    std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "-" +
                    std::to_string(sequence.fetch_add(1)) + ".tmp";
            const auto path = directory / name;
            HANDLE handle = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr,
                    CREATE_NEW, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_DELETE_ON_CLOSE | FILE_FLAG_WRITE_THROUGH, nullptr);
            if (handle == INVALID_HANDLE_VALUE) { continue; }
            const int descriptor = _open_osfhandle(reinterpret_cast<intptr_t>(handle), _O_BINARY | _O_RDWR);
            if (descriptor < 0) { CloseHandle(handle); break; }
            spool = _fdopen(descriptor, "w+b");
            if (!spool) { _close(descriptor); }
        }
#else
        auto pattern = (directory / ".llama-restore-stage-XXXXXX").string();
        std::vector<char> name(pattern.begin(), pattern.end()); name.push_back('\0');
        const int descriptor = mkstemp(name.data());
        if (descriptor >= 0) {
            unlink(name.data());
            spool = fdopen(descriptor, "w+b");
            if (!spool) { close(descriptor); }
        }
#endif
        if (!spool) { throw std::runtime_error("cannot create bounded SSD state staging file"); }
        spool_buffer.resize(1024 * 1024);
        if (std::setvbuf(spool, spool_buffer.data(), _IOFBF, spool_buffer.size()) != 0) {
            throw std::runtime_error("cannot configure bounded SSD staging buffer");
        }
    }
    llama_file * file;
    std::string source_path;
    size_t original_size;
    std::shared_ptr<llama_storage::verified_reader> verified_source;
    size_t source_cursor = 0;
    size_t size_read = 0;
    size_t payload_count = 0;
    size_t spool_bytes = 0;
    FILE * spool = nullptr;
    std::vector<char> spool_buffer;
#if defined(_WIN32)
    HANDLE source_pin = INVALID_HANDLE_VALUE;
#endif
    std::vector<read_info> rinfos;
    std::vector<std::function<void()>> callbacks;
};
