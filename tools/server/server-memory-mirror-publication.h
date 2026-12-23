#pragma once

#include "hash/hash.h"
#include "hash/sha256/sha256.h"
#include <array>
#include <algorithm>
#include <functional>
#include <vector>
#include "json.h"
#include <filesystem>
#include <fstream>
#include <chrono>
#include <atomic>
#include <stdexcept>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace server_memory_mirror {
namespace fs = std::filesystem;
using json = nlohmann::json;
inline std::string digest(const std::string & s) { return hash_sha256_hex(s.data(), s.size()); }
inline std::string read(const fs::path & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("mirror artifact unavailable");
    std::string bytes((std::istreambuf_iterator<char>(in)), {});
    if (in.bad()) throw std::runtime_error("mirror artifact read failed");
    return bytes;
}
inline std::string finish_hash(sha256_t state) {
    unsigned char bytes[32]; sha256_final(&state, bytes);
    static const char hex[] = "0123456789abcdef";
    std::string result; result.reserve(64);
    for (auto byte : bytes) { result += hex[byte >> 4]; result += hex[byte & 15]; }
    return result;
}
inline void check_cancelled(const std::function<bool()> & cancelled) {
    if (cancelled && cancelled()) throw std::runtime_error("mirror export cancelled; prior generation preserved");
}
inline std::string digest_file(const fs::path & path, const std::function<bool()> & cancelled = {}) {
    check_cancelled(cancelled);
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("mirror artifact unavailable");
    sha256_t state; sha256_init(&state);
    std::array<char, 65536> chunk;
    while (in) {
        check_cancelled(cancelled);
        in.read(chunk.data(), chunk.size());
        sha256_update(&state, reinterpret_cast<const unsigned char *>(chunk.data()), static_cast<size_t>(in.gcount()));
    }
    if (!in.eof() || in.bad()) throw std::runtime_error("mirror artifact read failed");
    return finish_hash(state);
}
inline void durable_flush(const fs::path & path) {
#if defined(_WIN32)
    HANDLE file = CreateFileW(path.c_str(), GENERIC_WRITE, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) throw std::runtime_error("mirror flush open failed");
    const bool ok = FlushFileBuffers(file) != 0; CloseHandle(file);
#else
    int file = ::open(path.c_str(), O_WRONLY);
    if (file < 0) throw std::runtime_error("mirror flush open failed");
    const bool ok = ::fsync(file) == 0; ::close(file);
#endif
    if (!ok) throw std::runtime_error("mirror artifact durable flush failed");
}
// Hash the exact bytes accepted by the file buffer, independently of readback.
class hashing_buffer : public std::streambuf {
    std::streambuf * destination_;
    sha256_t hash_;
    std::function<bool()> cancelled_;
protected:
    std::streamsize xsputn(const char * data, std::streamsize count) override {
        std::streamsize written = 0;
        while (written < count) {
            check_cancelled(cancelled_);
            const auto amount = std::min<std::streamsize>(count - written, 65536);
            const auto accepted = destination_->sputn(data + written, amount);
            if (accepted > 0) sha256_update(&hash_, reinterpret_cast<const unsigned char *>(data + written), static_cast<size_t>(accepted));
            written += accepted;
            if (accepted != amount) break;
        }
        return written;
    }
    int_type overflow(int_type c) override {
        if (traits_type::eq_int_type(c, traits_type::eof())) return traits_type::not_eof(c);
        const char byte = traits_type::to_char_type(c);
        return xsputn(&byte, 1) == 1 ? c : traits_type::eof();
    }
    int sync() override { return destination_->pubsync(); }
public:
    explicit hashing_buffer(std::streambuf * destination, const std::function<bool()> & cancelled = {}) : destination_(destination), cancelled_(cancelled) { sha256_init(&hash_); }
    std::string digest() const { return finish_hash(hash_); }
};
class streamed_artifact {
    fs::path path_;
    std::function<bool()> cancelled_;
    std::ofstream file_;
    hashing_buffer buffer_;
public:
    std::ostream stream;
    explicit streamed_artifact(const fs::path & path, const std::function<bool()> & cancelled = {}) : path_(path), cancelled_(cancelled), file_(path, std::ios::binary | std::ios::trunc),
        buffer_(file_.rdbuf(), cancelled), stream(&buffer_) {
        if (!file_) throw std::runtime_error("mirror artifact create failed");
        stream.exceptions(std::ios::badbit | std::ios::failbit);
    }
    std::string finish() {
        check_cancelled(cancelled_);
        stream.flush(); file_.close();
        if (!file_) throw std::runtime_error("mirror artifact close failed");
        const auto expected = buffer_.digest();
        durable_flush(path_);
        if (digest_file(path_, cancelled_) != expected) throw std::runtime_error("mirror artifact durable readback failed");
        return expected;
    }
};
inline void durable_write(const fs::path & path, const std::string & bytes) {
    streamed_artifact output(path);
    output.stream.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    output.finish();
}
inline void sync_directory(const fs::path & path) {
#if !defined(_WIN32)
    int directory = ::open(path.c_str(), O_RDONLY | O_DIRECTORY);
    if (directory < 0) throw std::runtime_error("mirror directory open failed");
    const bool ok = ::fsync(directory) == 0; ::close(directory);
    if (!ok) throw std::runtime_error("mirror directory flush failed");
#else
    (void) path; // Windows publication uses write-through rename below.
#endif
}
inline fs::path create_staging(const fs::path & root) {
    fs::create_directories(root);
    static std::atomic<uint64_t> sequence{0};
    for (;;) {
        const auto nonce = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "-" + std::to_string(++sequence);
        const auto staging = root / ("pending-" + nonce);
        // Exclusive creation also protects against another process choosing the nonce.
        if (fs::create_directory(staging)) return staging;
    }
}
// Own exactly the temporary paths exclusively created by this invocation.
// Never recurse or inspect another writer's staging or immutable generations.
class staging_workspace {
    fs::path directory_;
    bool owns_directory_ = true;
public:
    explicit staging_workspace(const fs::path & root) : directory_(create_staging(root)) {}
    staging_workspace(const staging_workspace &) = delete;
    staging_workspace & operator=(const staging_workspace &) = delete;
    const fs::path & path() const { return directory_; }
    fs::path pointer_path() const { return directory_.parent_path() / (directory_.filename().u8string() + ".tmp"); }
    void published() { owns_directory_ = false; }
    ~staging_workspace() {
        std::error_code ignored;
        fs::remove(pointer_path(), ignored);
        if (!owns_directory_) return;
        for (const auto * name : {"core_memory.md", "timeline.md", "merkle_chain.json"}) fs::remove(directory_ / name, ignored);
        fs::remove(directory_, ignored); // Only succeeds if empty; never recurse.
    }
};
inline fs::path resolve(const fs::path & root) {
    if (!fs::exists(root / "current.json")) return root; // Legacy export.
    const auto doc = json::parse(read(root / "current.json"));
    const auto generation = doc.at("generation").get<std::string>();
    if (generation.size() != 64 || generation.find_first_not_of("0123456789abcdef") != std::string::npos)
        throw std::runtime_error("invalid mirror generation");
    const auto target = root / generation;
    if (digest_file(target / "merkle_chain.json") != generation)
        throw std::runtime_error("mirror generation manifest digest mismatch");
    return target;
}
// The caller supplies a scope-specific root. Every generation is immutable;
// current.json is the sole commit point and is replaced atomically, last.
inline fs::path publish_staged(const fs::path & root, staging_workspace & workspace,
                              const std::vector<std::pair<std::string, std::string>> & artifact_digests,
                              const std::string & manifest, const std::function<bool()> & cancelled = {}) {
    check_cancelled(cancelled);
    const auto & staging = workspace.path();
    const auto generation = digest(manifest);
    const auto target = root / generation;
    durable_write(staging / "merkle_chain.json", manifest);
    // Recheck staged bytes before the immutable directory publication.
    for (const auto & item : artifact_digests)
        if (digest_file(staging / item.first, cancelled) != item.second) throw std::runtime_error("mirror staged artifact tampered");
    sync_directory(staging);
    check_cancelled(cancelled);
    if (!fs::exists(target)) {
#if defined(_WIN32)
        if (MoveFileExW(staging.c_str(), target.c_str(), MOVEFILE_WRITE_THROUGH)) workspace.published();
        else if (!fs::is_directory(target)) throw std::runtime_error("mirror generation publication failed");
#else
        std::error_code ec; fs::rename(staging, target, ec);
        if (!ec) workspace.published();
        else if (!fs::is_directory(target)) throw std::runtime_error("mirror generation publication failed");
#endif
    }
    if (read(target / "merkle_chain.json") != manifest) throw std::runtime_error("mirror generation conflict");
    for (const auto & item : artifact_digests)
        if (digest_file(target / item.first, cancelled) != item.second) throw std::runtime_error("mirror generation tampered");
    sync_directory(root);
    const auto pointer = workspace.pointer_path();
    durable_write(pointer, json({{"version", 1}, {"generation", generation}}).dump());
    check_cancelled(cancelled);
#if defined(_WIN32)
    if (!MoveFileExW(pointer.c_str(), (root / "current.json").c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
        throw std::runtime_error("mirror commit pointer replacement failed");
#else
    fs::rename(pointer, root / "current.json");
    sync_directory(root);
#endif
    return target;
}
// Compatibility helper for existing small in-memory callers.
inline fs::path publish(const fs::path & root,
                        const std::vector<std::pair<std::string, std::string>> & artifacts,
                        const std::string & manifest) {
    staging_workspace workspace(root);
    const auto & staging = workspace.path();
    std::vector<std::pair<std::string, std::string>> hashes;
    for (const auto & item : artifacts) {
        streamed_artifact output(staging / item.first);
        output.stream.write(item.second.data(), static_cast<std::streamsize>(item.second.size()));
        hashes.emplace_back(item.first, output.finish());
    }
    return publish_staged(root, workspace, hashes, manifest);
}
} // namespace server_memory_mirror
