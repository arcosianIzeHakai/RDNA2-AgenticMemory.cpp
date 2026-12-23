#include "server-tool-replay.h"

#include "hash/hash.h"
extern "C" {
#include "hash/sha256/sha256.h"
}

#include <algorithm>
#include <array>
#include <cerrno>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#if defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#else
#include <sys/file.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace server_tool_replay {
namespace fs = std::filesystem;
using server_memory_archive::json;

namespace {

struct dispatch_turn_state {
    std::mutex mutex;
    std::condition_variable changed;
    bool occupied = false;
    size_t waiters = 0;
};

std::mutex dispatch_turn_registry_mutex;
std::unordered_map<std::string, std::shared_ptr<dispatch_turn_state>> dispatch_turn_registry;

void discard_idle_dispatch_turn(const std::string & key, const std::shared_ptr<dispatch_turn_state> & state) {
    std::lock_guard<std::mutex> registry_lock(dispatch_turn_registry_mutex);
    std::lock_guard<std::mutex> state_lock(state->mutex);
    const auto found = dispatch_turn_registry.find(key);
    if (!state->occupied && state->waiters == 0 && found != dispatch_turn_registry.end() && found->second == state) {
        dispatch_turn_registry.erase(found);
    }
}

class file_guard {
public:
    explicit file_guard(const fs::path & path) {
#if defined(_WIN32)
        std::error_code ec;
        const bool directory = fs::is_directory(path, ec) && !ec;
        handle_ = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN |
                        (directory ? FILE_FLAG_BACKUP_SEMANTICS : 0), nullptr);
        if (handle_ == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot lock replay target against concurrent writes");
#else
        std::error_code ec;
        const bool directory = fs::is_directory(path, ec) && !ec;
        int flags = O_RDONLY;
#ifdef O_CLOEXEC
        flags |= O_CLOEXEC;
#endif
#ifdef O_NOFOLLOW
        flags |= O_NOFOLLOW;
#endif
        if (directory) {
#ifdef O_DIRECTORY
            flags |= O_DIRECTORY;
#endif
        }
        fd_ = open(path.c_str(), flags);
        if (fd_ < 0 || flock(fd_, LOCK_SH | LOCK_NB) != 0) {
            if (fd_ >= 0) close(fd_);
            fd_ = -1;
            throw std::runtime_error("cannot lock replay target for a stable read");
        }
#endif
    }
    ~file_guard() {
#if defined(_WIN32)
        if (handle_ != INVALID_HANDLE_VALUE) CloseHandle(handle_);
#else
        if (fd_ >= 0) { flock(fd_, LOCK_UN); close(fd_); }
#endif
    }
    file_guard(const file_guard &) = delete;
    file_guard & operator=(const file_guard &) = delete;
private:
#if defined(_WIN32)
    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
};

std::string digest(const std::string & text) {
    return hash_sha256_hex(text.data(), text.size());
}

#if !defined(_WIN32)
bool same_stat_snapshot(const struct stat & a, const struct stat & b) {
#if defined(__APPLE__)
    const auto a_mtime = a.st_mtimespec;
    const auto b_mtime = b.st_mtimespec;
    const auto a_ctime = a.st_ctimespec;
    const auto b_ctime = b.st_ctimespec;
#else
    const auto a_mtime = a.st_mtim;
    const auto b_mtime = b.st_mtim;
    const auto a_ctime = a.st_ctim;
    const auto b_ctime = b.st_ctim;
#endif
    return a.st_dev == b.st_dev && a.st_ino == b.st_ino && a.st_mode == b.st_mode &&
            a.st_nlink == b.st_nlink && a.st_size == b.st_size &&
            a_mtime.tv_sec == b_mtime.tv_sec && a_mtime.tv_nsec == b_mtime.tv_nsec &&
            a_ctime.tv_sec == b_ctime.tv_sec && a_ctime.tv_nsec == b_ctime.tv_nsec;
}

std::string directory_version(const fs::path & path) {
    struct stat value{};
    if (lstat(path.c_str(), &value) != 0 || !S_ISDIR(value.st_mode) || S_ISLNK(value.st_mode)) {
        throw std::runtime_error("read-only replay directory changed or became inaccessible");
    }
#if defined(__APPLE__)
    const auto mtime = value.st_mtimespec;
    const auto ctime = value.st_ctimespec;
#else
    const auto mtime = value.st_mtim;
    const auto ctime = value.st_ctim;
#endif
    return std::to_string(static_cast<uint64_t>(value.st_dev)) + ":" +
            std::to_string(static_cast<uint64_t>(value.st_ino)) + ":" +
            std::to_string(static_cast<uint64_t>(value.st_mode)) + ":" +
            std::to_string(mtime.tv_sec) + ":" + std::to_string(mtime.tv_nsec) + ":" +
            std::to_string(ctime.tv_sec) + ":" + std::to_string(ctime.tv_nsec);
}
#else
std::string directory_version(const fs::path & path) {
    std::error_code ec;
    const auto status = fs::symlink_status(path, ec);
    if (ec || fs::is_symlink(status) || !fs::is_directory(status)) {
        throw std::runtime_error("read-only replay directory changed or became inaccessible");
    }
    const auto written = fs::last_write_time(path, ec);
    if (ec) throw std::runtime_error("cannot read read-only replay directory version");
    return std::to_string(written.time_since_epoch().count());
}
#endif

std::string file_digest(const fs::path & path) {
#if defined(_WIN32)
    std::error_code ec;
    if (!fs::is_regular_file(path, ec) || ec) throw std::runtime_error("replay target is not a regular file");
    const auto size = fs::file_size(path, ec);
    if (ec) throw std::runtime_error("cannot stat replay target");
    if (size > max_record_bytes) throw std::runtime_error("replay target exceeds the 256 MiB file limit");

    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open replay target");
    sha256_t state;
    sha256_init(&state);
    std::array<char, 64 * 1024> buffer{};
    uint64_t read_bytes = 0;
    while (input) {
        input.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        const auto got = input.gcount();
        if (got > 0) {
            read_bytes += static_cast<uint64_t>(got);
            if (read_bytes > max_record_bytes) throw std::runtime_error("replay target changed beyond the 256 MiB file limit");
            sha256_update(&state, reinterpret_cast<const unsigned char *>(buffer.data()), static_cast<size_t>(got));
        }
    }
    if (input.bad() || read_bytes != size) throw std::runtime_error("replay target changed or failed during hashing");
#else
    int flags = O_RDONLY;
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
#ifdef O_NOFOLLOW
    flags |= O_NOFOLLOW;
#endif
    const int fd = open(path.c_str(), flags);
    if (fd < 0) throw std::runtime_error("cannot open replay target without following links");
    if (flock(fd, LOCK_SH | LOCK_NB) != 0) {
        close(fd);
        throw std::runtime_error("cannot lock replay target for a stable read");
    }
    struct stat before{};
    struct stat after{};
    if (fstat(fd, &before) != 0 || !S_ISREG(before.st_mode) || before.st_size < 0 ||
            static_cast<uint64_t>(before.st_size) > max_record_bytes) {
        flock(fd, LOCK_UN);
        close(fd);
        throw std::runtime_error("replay target is not a bounded regular file");
    }
    const uint64_t size = static_cast<uint64_t>(before.st_size);
    sha256_t state;
    sha256_init(&state);
    std::array<char, 64 * 1024> buffer{};
    uint64_t read_bytes = 0;
    for (;;) {
        const ssize_t got = read(fd, buffer.data(), buffer.size());
        if (got < 0 && errno == EINTR) continue;
        if (got < 0) {
            flock(fd, LOCK_UN);
            close(fd);
            throw std::runtime_error("replay target failed during hashing");
        }
        if (got == 0) break;
        read_bytes += static_cast<uint64_t>(got);
        if (read_bytes > max_record_bytes) {
            flock(fd, LOCK_UN);
            close(fd);
            throw std::runtime_error("replay target changed beyond the 256 MiB file limit");
        }
        sha256_update(&state, reinterpret_cast<const unsigned char *>(buffer.data()), static_cast<size_t>(got));
    }
    const bool stable = fstat(fd, &after) == 0 && same_stat_snapshot(before, after) && read_bytes == size;
    flock(fd, LOCK_UN);
    close(fd);
    if (!stable) throw std::runtime_error("replay target changed during hashing");
#endif

    unsigned char bytes[32];
    sha256_final(&state, bytes);
    static constexpr char hex[] = "0123456789abcdef";
    std::string result;
    result.reserve(64);
    for (const unsigned char byte : bytes) {
        result.push_back(hex[byte >> 4]);
        result.push_back(hex[byte & 15]);
    }
    return result;
}

bool path_within(const fs::path & root, const fs::path & file);

// Recursive read-only operations bind their replay identity to the complete
// bounded tree, not just the directory's metadata. Symlinks and special files
// are refused because their effective contents may escape the registered
// workspace or vary independently from the enumerated tree.
std::string directory_digest(const fs::path & root) {
    struct item { std::string relative; fs::path absolute; bool directory; uint64_t size; std::string version; };
    constexpr size_t max_entries = 16384;
    constexpr size_t max_manifest_bytes = 4 * 1024 * 1024;
    std::vector<item> items;
    size_t manifest_bytes = 0;
    std::error_code ec;
    file_guard stable_root(root);
    const std::string root_version = directory_version(root);
    fs::recursive_directory_iterator it(root, fs::directory_options::none, ec), end;
    if (ec) throw std::runtime_error("cannot enumerate read-only replay directory");
    for (; it != end; it.increment(ec)) {
        if (ec) throw std::runtime_error("read-only replay directory changed or became inaccessible during enumeration");
        const auto status = it->symlink_status(ec);
        if (ec) throw std::runtime_error("cannot inspect read-only replay directory entry");
        if (fs::is_symlink(status)) throw std::runtime_error("read-only replay directory contains a symlink");
        const bool is_dir = fs::is_directory(status);
        if (!is_dir && !fs::is_regular_file(status))
            throw std::runtime_error("read-only replay directory contains a special file");
        const auto absolute = fs::canonical(it->path(), ec);
        if (ec || !path_within(root, absolute)) throw std::runtime_error("read-only replay entry escapes its registered directory");
        const auto relative_path = absolute.lexically_relative(root);
        const std::string relative = relative_path.generic_u8string();
        const uint64_t size = is_dir ? 0 : fs::file_size(absolute, ec);
        if (ec) throw std::runtime_error("cannot stat read-only replay file");
        if (relative.empty() || relative.size() > 32768 || items.size() >= max_entries ||
                relative.size() + sizeof(uint64_t) + 1 > max_manifest_bytes - manifest_bytes)
            throw std::runtime_error("read-only replay directory exceeds its bounded manifest limits");
        manifest_bytes += relative.size() + sizeof(uint64_t) + 1;
        items.push_back({relative, absolute, is_dir, size, is_dir ? directory_version(absolute) : std::string()});
    }
    std::sort(items.begin(), items.end(), [](const item & a, const item & b) { return a.relative < b.relative; });

    sha256_t state;
    sha256_init(&state);
    static constexpr char domain[] = "read_only_directory_snapshot_v1";
    sha256_update(&state, reinterpret_cast<const unsigned char *>(domain), sizeof(domain) - 1);
    uint64_t total_file_bytes = 0;
    auto update_field = [&](const std::string & value) {
        const uint64_t bytes = value.size();
        sha256_update(&state, reinterpret_cast<const unsigned char *>(&bytes), sizeof(bytes));
        if (!value.empty()) sha256_update(&state, reinterpret_cast<const unsigned char *>(value.data()), value.size());
    };
    for (const auto & entry : items) {
        update_field(entry.relative);
        const char kind = entry.directory ? 'd' : 'f';
        sha256_update(&state, reinterpret_cast<const unsigned char *>(&kind), 1);
        if (!entry.directory) {
            if (entry.size > max_record_bytes - total_file_bytes)
                throw std::runtime_error("read-only replay directory exceeds the 256 MiB content limit");
            total_file_bytes += entry.size;
            file_guard stable_file(entry.absolute);
            const auto before_size = fs::file_size(entry.absolute, ec);
            if (ec || before_size != entry.size) throw std::runtime_error("read-only replay file changed during snapshot hashing");
            const std::string content_hash = file_digest(entry.absolute);
            const auto after_size = fs::file_size(entry.absolute, ec);
            if (ec || after_size != entry.size) throw std::runtime_error("read-only replay file changed during snapshot hashing");
            update_field(std::to_string(entry.size));
            update_field(content_hash);
        }
    }
    // Directory timestamps catch entries added, removed or renamed while the
    // iterator was walking/hashing. On POSIX, directory_version includes
    // inode, nanosecond mtime and ctime because flock is only advisory there.
    if (directory_version(root) != root_version) {
        throw std::runtime_error("read-only replay directory changed during snapshot hashing");
    }
    for (const auto & entry : items) {
        if (entry.directory && directory_version(entry.absolute) != entry.version) {
            throw std::runtime_error("read-only replay directory changed during snapshot hashing");
        }
    }
    unsigned char bytes[32];
    sha256_final(&state, bytes);
    static constexpr char hex[] = "0123456789abcdef";
    std::string result;
    result.reserve(64);
    for (const unsigned char byte : bytes) {
        result.push_back(hex[byte >> 4]);
        result.push_back(hex[byte & 15]);
    }
    return result;
}

std::string target_digest(const fs::path & path) {
    std::error_code ec;
    if (fs::is_directory(path, ec) && !ec) return directory_digest(path);
    if (ec) throw std::runtime_error("cannot inspect replay target type");
    return file_digest(path);
}

bool path_within(const fs::path & root, const fs::path & file) {
    auto r = root.begin();
    auto f = file.begin();
    for (; r != root.end(); ++r, ++f) {
        if (f == file.end() || *r != *f) return false;
    }
    return true;
}

std::string canonical_replay_target(const std::string & input, const std::string & root, bool allow_directory) {
    if (input.empty() || input.size() > 32768) throw std::runtime_error("replay target path is missing or too long");
    std::error_code ec;
    const fs::path path = fs::canonical(fs::u8path(input), ec);
    if (ec || !path.is_absolute()) throw std::runtime_error("replay target path cannot be canonicalized");
    const fs::path boundary = fs::canonical(fs::u8path(root), ec);
    if (ec || !fs::is_directory(boundary, ec) || ec) throw std::runtime_error("replay workspace root is unavailable");
    if (!path_within(boundary, path)) throw std::runtime_error("replay target is outside the registered workspace");
    const bool regular = fs::is_regular_file(path, ec) && !ec;
    if (!regular && !(allow_directory && fs::is_directory(path, ec) && !ec))
        throw std::runtime_error("replay target is not an allowed regular file or directory");
    return path.u8string();
}

std::string make_key(
        const char * version,
        const server_memory_archive::identity & id,
        const std::string & tool_name,
        const std::string & args,
        const std::string & path,
        const std::string & file_hash,
        const std::string & workspace,
        const std::string & context_bytes) {
    // Length-prefix every field to avoid separator ambiguity. Identity is
    // also enforced by the archive's auxiliary-event namespace.
    std::string material = version;
    auto append = [&](const std::string & part) {
        material += std::to_string(part.size());
        material.push_back(':');
        material.append(part);
    };
    append(id.profile_id);
    append(id.conversation_id);
    append(id.branch_id);
    append(tool_name);
    append(args);
    append(path);
    append(file_hash);
    append(workspace);
    append(context_bytes);
    return digest(material);
}

std::string exact_key(
        const server_memory_archive::identity & id,
        const std::string & tool_name,
        const std::string & args,
        const std::string & path,
        const std::string & file_hash,
        const std::string & workspace,
        const std::string & context_bytes) {
    return make_key("tool_replay_v2", id, tool_name, args, path, file_hash, workspace, context_bytes);
}

std::string legacy_exact_key(
        const server_memory_archive::identity & id,
        const std::string & tool_name,
        const std::string & args,
        const std::string & path,
        const std::string & file_hash,
        const std::string & workspace,
        const std::string & context_bytes) {
    return make_key("tool_replay_v1", id, tool_name, args, path, file_hash, workspace, context_bytes);
}

std::string canonical_arguments(const json & parsed, const std::string & path_argument,
        const std::string & canonical_path) {
    json normalized = parsed;
    normalized[path_argument] = canonical_path;
    return normalized.dump();
}

std::string receipt_digest(const std::string & request_sha256, const std::string & file_sha256,
        const std::string & result_sha256, bool replayable) {
    std::string material = "read_only_tool_receipt_v1";
    auto append = [&](const std::string & part) {
        material += std::to_string(part.size());
        material.push_back(':');
        material.append(part);
    };
    append(request_sha256);
    append(file_sha256);
    append(result_sha256);
    append(replayable ? "1" : "0");
    return digest(material);
}

json serialize_receipt(const replay_receipt & receipt) {
    return json{{"schema", "read_only_tool_receipt_v1"},
            {"request_sha256", receipt.request_sha256}, {"file_sha256", receipt.file_sha256},
            {"result_sha256", receipt.result_sha256}, {"receipt_sha256", receipt.receipt_sha256},
            {"replayable", receipt.replayable}, {"replayed", receipt.replayed}};
}

bool read_receipt(const json & value, replay_receipt & receipt) {
    if (!value.is_object() || value.value("schema", std::string()) != "read_only_tool_receipt_v1" ||
            !value.contains("request_sha256") || !value.at("request_sha256").is_string() ||
            !value.contains("file_sha256") || !value.at("file_sha256").is_string() ||
            !value.contains("result_sha256") || !value.at("result_sha256").is_string() ||
            !value.contains("receipt_sha256") || !value.at("receipt_sha256").is_string() ||
            !value.contains("replayable") || !value.at("replayable").is_boolean() ||
            !value.contains("replayed") || !value.at("replayed").is_boolean()) return false;
    receipt.request_sha256 = value.at("request_sha256").get<std::string>();
    receipt.file_sha256 = value.at("file_sha256").get<std::string>();
    receipt.result_sha256 = value.at("result_sha256").get<std::string>();
    receipt.receipt_sha256 = value.at("receipt_sha256").get<std::string>();
    receipt.replayable = value.at("replayable").get<bool>();
    receipt.replayed = value.at("replayed").get<bool>();
    return receipt.request_sha256.size() == 64 && receipt.file_sha256.size() == 64 &&
            receipt.result_sha256.size() == 64 && receipt.receipt_sha256.size() == 64 &&
            receipt.receipt_sha256 == receipt_digest(receipt.request_sha256, receipt.file_sha256,
                    receipt.result_sha256, receipt.replayable);
}

bool successful_json_result(const std::string & bytes) {
    try {
        const json value = json::parse(bytes);
        if (value.is_object()) {
            if (value.contains("isError") && value.at("isError").is_boolean() && value.at("isError").get<bool>()) return false;
            if (value.contains("error") && !value.at("error").is_null() && value.at("error") != false && value.at("error") != "") return false;
        }
        return true;
    } catch (...) {
        return false;
    }
}

class duplicate_key_scan {
public:
    explicit duplicate_key_scan(const std::string & input) : input_(input) {}
    bool has_duplicates() {
        try {
            skip_space();
            scan_value();
            skip_space();
            return position_ != input_.size() || duplicate_;
        } catch (...) {
            return true;
        }
    }
private:
    const std::string & input_;
    size_t position_ = 0;
    bool duplicate_ = false;

    void skip_space() {
        while (position_ < input_.size() && (input_[position_] == ' ' || input_[position_] == '\t' ||
                input_[position_] == '\r' || input_[position_] == '\n')) ++position_;
    }
    size_t scan_string_end() {
        if (position_ >= input_.size() || input_[position_] != '"') throw std::runtime_error("invalid JSON string");
        ++position_;
        while (position_ < input_.size()) {
            const char c = input_[position_++];
            if (c == '"') return position_;
            if (c == '\\') {
                if (position_ >= input_.size()) throw std::runtime_error("invalid JSON escape");
                ++position_;
            }
        }
        throw std::runtime_error("unterminated JSON string");
    }
    std::string scan_key() {
        const size_t start = position_;
        const size_t end = scan_string_end();
        return json::parse(input_.substr(start, end - start)).get<std::string>();
    }
    void scan_value() {
        skip_space();
        if (position_ >= input_.size()) throw std::runtime_error("missing JSON value");
        if (input_[position_] == '{') {
            ++position_;
            skip_space();
            if (position_ < input_.size() && input_[position_] == '}') { ++position_; return; }
            std::set<std::string> keys;
            for (;;) {
                skip_space();
                if (!keys.insert(scan_key()).second) duplicate_ = true;
                skip_space();
                if (position_ >= input_.size() || input_[position_++] != ':') throw std::runtime_error("invalid JSON object");
                scan_value();
                skip_space();
                if (position_ >= input_.size()) throw std::runtime_error("unterminated JSON object");
                const char separator = input_[position_++];
                if (separator == '}') return;
                if (separator != ',') throw std::runtime_error("invalid JSON object separator");
            }
        }
        if (input_[position_] == '[') {
            ++position_;
            skip_space();
            if (position_ < input_.size() && input_[position_] == ']') { ++position_; return; }
            for (;;) {
                scan_value();
                skip_space();
                if (position_ >= input_.size()) throw std::runtime_error("unterminated JSON array");
                const char separator = input_[position_++];
                if (separator == ']') return;
                if (separator != ',') throw std::runtime_error("invalid JSON array separator");
            }
        }
        if (input_[position_] == '"') { (void) scan_string_end(); return; }
        while (position_ < input_.size() && input_[position_] != ',' && input_[position_] != ']' &&
                input_[position_] != '}' && input_[position_] != ' ' && input_[position_] != '\t' &&
                input_[position_] != '\r' && input_[position_] != '\n') ++position_;
        if (position_ == 0) throw std::runtime_error("invalid JSON primitive");
    }
};

} // namespace

json make_transcript_result_envelope(const std::string & result_bytes, const replay_receipt & receipt) {
    replay_receipt validated;
    if (result_bytes.size() > max_record_bytes || !receipt.replayable || receipt.source_id.size() != 68 ||
            receipt.source_id.compare(0, 4, "aux-") != 0 || receipt.source_id.substr(4).find_first_not_of("0123456789abcdef") != std::string::npos ||
            !read_receipt(serialize_receipt(receipt), validated)) {
        throw std::invalid_argument("cannot create a transcript envelope from an invalid replay receipt or oversized result");
    }
    return {{"_llama_tool_result_v1", {
            {"result_bytes", result_bytes},
            {"receipt_source_id", receipt.source_id},
            {"receipt_sha256", receipt.receipt_sha256},
    }}};
}

bool parse_transcript_result_envelope(const json & content, transcript_result_envelope & out, std::string & error) {
    out = {};
    error.clear();
    constexpr const char * marker = "_llama_tool_result_v1";
    json wrapper;
    try {
        if (content.is_string()) {
            const std::string bytes = content.get<std::string>();
            if (bytes.find(marker) == std::string::npos) return true;
            wrapper = json::parse(bytes);
        } else if (content.is_object() && content.contains(marker)) {
            wrapper = content;
        } else {
            return true;
        }
        if (!wrapper.is_object() || !wrapper.contains(marker)) return true;
        if (wrapper.size() != 1 || !wrapper.at(marker).is_object()) {
            error = "reserved replay result envelope has an invalid outer shape";
            return false;
        }
        const json & metadata = wrapper.at(marker);
        if (metadata.size() != 3 || !metadata.contains("result_bytes") || !metadata.at("result_bytes").is_string() ||
                !metadata.contains("receipt_source_id") || !metadata.at("receipt_source_id").is_string() ||
                !metadata.contains("receipt_sha256") || !metadata.at("receipt_sha256").is_string()) {
            error = "reserved replay result envelope metadata is malformed";
            return false;
        }
        out.result_bytes = metadata.at("result_bytes").get<std::string>();
        out.receipt_source_id = metadata.at("receipt_source_id").get<std::string>();
        out.receipt_sha256 = metadata.at("receipt_sha256").get<std::string>();
        if (out.result_bytes.size() > max_record_bytes || out.receipt_source_id.size() != 68 ||
                out.receipt_source_id.compare(0, 4, "aux-") != 0 ||
                out.receipt_source_id.substr(4).find_first_not_of("0123456789abcdef") != std::string::npos ||
                out.receipt_sha256.size() != 64 ||
                out.receipt_sha256.find_first_not_of("0123456789abcdef") != std::string::npos) {
            error = "reserved replay result envelope failed its identity or size bounds";
            out = {};
            return false;
        }
        out.present = true;
        return true;
    } catch (const std::exception & e) {
        error = std::string("reserved replay result envelope could not be parsed: ") + e.what();
        out = {};
        return false;
    } catch (...) {
        error = "reserved replay result envelope could not be parsed";
        out = {};
        return false;
    }
}

bool dispatch_turn::acquire(const std::string & request_sha256, std::chrono::milliseconds timeout, std::string & error,
        const std::function<bool()> & should_cancel) {
    error.clear();
    if (acquired_) {
        error = "dispatch turn is already acquired";
        return false;
    }
    if (request_sha256.size() != 64 || timeout.count() <= 0) {
        error = "dispatch turn requires a SHA-256 key and positive timeout";
        return false;
    }

    std::shared_ptr<dispatch_turn_state> state;
    {
        std::lock_guard<std::mutex> registry_lock(dispatch_turn_registry_mutex);
        auto & entry = dispatch_turn_registry[request_sha256];
        if (!entry) entry = std::make_shared<dispatch_turn_state>();
        state = entry;
        std::lock_guard<std::mutex> state_lock(state->mutex);
        ++state->waiters;
    }

    std::unique_lock<std::mutex> state_lock(state->mutex);
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    bool ready = false;
    bool cancelled = false;
    bool cancel_callback_failed = false;
    while (!ready) {
        if (should_cancel) {
            try {
                cancelled = should_cancel();
            } catch (...) {
                cancel_callback_failed = true;
                break;
            }
            if (cancelled) break;
        }
        if (!state->occupied) {
            ready = true;
            break;
        }
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) break;
        state->changed.wait_until(state_lock, std::min(deadline, now + std::chrono::milliseconds(25)));
    }
    --state->waiters;
    if (!ready) {
        state_lock.unlock();
        discard_idle_dispatch_turn(request_sha256, state);
        error = cancel_callback_failed
                ? "cancellation callback failed while waiting for an identical read-only tool dispatch"
                : cancelled
                        ? "cancelled while waiting for an identical read-only tool dispatch"
                        : "timed out waiting for an identical read-only tool dispatch";
        return false;
    }
    state->occupied = true;
    state_lock.unlock();

    request_sha256_ = request_sha256;
    state_ = std::move(state);
    acquired_ = true;
    return true;
}

void dispatch_turn::release() noexcept {
    if (!acquired_ || !state_) return;
    auto state = std::static_pointer_cast<dispatch_turn_state>(state_);
    {
        std::lock_guard<std::mutex> registry_lock(dispatch_turn_registry_mutex);
        std::lock_guard<std::mutex> state_lock(state->mutex);
        state->occupied = false;
        state->changed.notify_all();
        const auto found = dispatch_turn_registry.find(request_sha256_);
        if (state->waiters == 0 && found != dispatch_turn_registry.end() && found->second == state) {
            dispatch_turn_registry.erase(found);
        }
    }
    state_.reset();
    request_sha256_.clear();
    acquired_ = false;
}

dispatch_turn::~dispatch_turn() {
    release();
}

adapter::adapter(server_memory_archive::archive & archive) : archive_(archive) {}

bool adapter::register_read_only_file_tool(
        const std::string & tool_name,
        const std::string & path_argument,
        const std::string & workspace_root,
        std::string & error,
        const std::set<std::string> & allowed_arguments) {
    error.clear();
    try {
        if (tool_name.empty() || tool_name.size() > 256 || path_argument.empty() || path_argument.size() > 128)
            throw std::runtime_error("tool name and one path argument are required");
        std::error_code ec;
        const auto root = fs::canonical(fs::u8path(workspace_root), ec);
        if (ec || !fs::is_directory(root, ec) || ec) throw std::runtime_error("read-only tool workspace root must be an existing directory");
        const std::string canonical_root = root.u8string();
        auto allowed = allowed_arguments;
        allowed.insert(path_argument);
        if (allowed.size() > 32 || std::any_of(allowed.begin(), allowed.end(), [](const std::string & name) {
                return name.empty() || name.size() > 128;
            })) throw std::runtime_error("read-only tool argument allowlist is invalid");
        if (!policies_.emplace(tool_name, policy{path_argument, canonical_root, std::move(allowed), false}).second)
            throw std::runtime_error("read-only tool is already registered");
        return true;
    } catch (const std::exception & e) {
        error = e.what();
        return false;
    }
}

bool adapter::register_read_only_directory_tool(
        const std::string & tool_name,
        const std::string & path_argument,
        const std::string & workspace_root,
        std::string & error,
        const std::set<std::string> & allowed_arguments) {
    if (!register_read_only_file_tool(tool_name, path_argument, workspace_root, error, allowed_arguments)) return false;
    policies_.at(tool_name).allow_directory = true;
    return true;
}

observation adapter::capture_observation(
        const server_memory_archive::identity & id,
        const std::string & tool_name,
        const std::string & arguments_json,
        const std::string & resolved_file_path,
        const std::string & context_bytes) {
    observation out;
    try {
        const auto configured = policies_.find(tool_name);
        if (configured == policies_.end()) throw std::runtime_error("tool is not registered as a read-only local-file operation");
        if (!id) throw std::runtime_error("replay requires profile, conversation and branch identity");
        if (arguments_json.empty() || arguments_json.size() > max_record_bytes)
            throw std::runtime_error("tool arguments are empty or exceed the 256 MiB record limit");
        const json args = json::parse(arguments_json);
        if (!args.is_object() || duplicate_key_scan(arguments_json).has_duplicates() ||
                !args.contains(configured->second.path_argument) || !args.at(configured->second.path_argument).is_string())
            throw std::runtime_error("tool arguments do not contain one unambiguous registered file path");
        for (auto it = args.begin(); it != args.end(); ++it) {
            if (configured->second.allowed_arguments.count(it.key()) == 0)
                throw std::runtime_error("tool arguments contain an unregistered or ambiguous operation field");
        }
        const std::string requested = args.at(configured->second.path_argument).get<std::string>();
        if (requested.empty()) throw std::runtime_error("registered file path argument is empty");
        const std::string canonical_path = canonical_replay_target(resolved_file_path,
                configured->second.workspace_root, configured->second.allow_directory);
        fs::path requested_path = fs::u8path(requested);
        if (!requested_path.is_absolute()) requested_path = fs::u8path(configured->second.workspace_root) / requested_path;
        if (canonical_replay_target(requested_path.u8string(), configured->second.workspace_root,
                configured->second.allow_directory) != canonical_path)
            throw std::runtime_error("resolved replay path does not match the tool argument");
        const std::string canonical_args = canonical_arguments(args, configured->second.path_argument, canonical_path);
        if (canonical_args.size() > max_record_bytes)
            throw std::runtime_error("canonical tool arguments exceed the 256 MiB record limit");
        file_guard stable_file(fs::u8path(canonical_path));
        out.scope = id;
        out.tool_name = tool_name;
        out.arguments_json = canonical_args;
        out.canonical_file_path = canonical_path;
        out.workspace_root = configured->second.workspace_root;
        out.file_sha256 = target_digest(fs::u8path(canonical_path));
        out.context_bytes = context_bytes;
        out.request_sha256 = exact_key(id, tool_name, canonical_args, canonical_path,
                out.file_sha256, out.workspace_root, context_bytes);
        out.valid = true;
    } catch (const std::exception & e) {
        out.error = e.what();
    }
    return out;
}

prepared_dispatch adapter::prepare_dispatch(
        const server_memory_archive::identity & id,
        const std::string & tool_name,
        const std::string & arguments_json,
        const std::string & resolved_file_path,
        const std::string & context_bytes) {
    prepared_dispatch out;
    out.observed = capture_observation(id, tool_name, arguments_json, resolved_file_path, context_bytes);
    if (!out.observed.valid) {
        out.error = out.observed.error;
        return out;
    }
    out.cached = lookup(id, tool_name, arguments_json, resolved_file_path, context_bytes);
    if (!out.cached.ok) {
        out.error = out.cached.error;
        return out;
    }
    if (out.cached.hit) {
        if (out.cached.receipt.request_sha256 != out.observed.request_sha256 ||
                out.cached.receipt.file_sha256 != out.observed.file_sha256) {
            out.cached = {};
            out.error = "replay target changed during dispatch preflight";
            return out;
        }
        out.observed = {};
        out.ok = true;
        return out;
    }
    // Confirm that the exact observation retained by the host still describes
    // the file after the archive lookup. A miss is never permission to execute
    // under a stale file fingerprint.
    const observation after_lookup = capture_observation(id, tool_name, arguments_json,
            resolved_file_path, context_bytes);
    if (!after_lookup.valid || after_lookup.request_sha256 != out.observed.request_sha256) {
        out.error = after_lookup.valid ? "replay target changed during dispatch preflight" : after_lookup.error;
        out.observed = {};
        return out;
    }
    out.ok = true;
    return out;
}

result adapter::lookup(
        const server_memory_archive::identity & id,
        const std::string & tool_name,
        const std::string & arguments_json,
        const std::string & resolved_file_path,
        const std::string & context_bytes) {
    result out;
    const observation observed = capture_observation(id, tool_name, arguments_json, resolved_file_path, context_bytes);
    if (!observed.valid) { out.error = observed.error; return out; }
    try {
        file_guard stable_file(fs::u8path(observed.canonical_file_path));
        const std::string key = observed.request_sha256;
        const std::string legacy_key = legacy_exact_key(id, tool_name, arguments_json,
                observed.canonical_file_path, observed.file_sha256, observed.workspace_root, context_bytes);
        json stored;
        std::string source_id, archive_error;
        bool legacy_record = false;
        bool found = archive_.get_auxiliary_event(id, id.branch_id, "read_only_tool_replay_v2", key,
                stored, source_id, archive_error);
        if (!archive_error.empty()) throw std::runtime_error("replay archive lookup failed: " + archive_error);
        if (!found && legacy_key != key) {
            found = archive_.get_auxiliary_event(id, id.branch_id, "read_only_tool_replay_v1", legacy_key,
                    stored, source_id, archive_error);
            if (!archive_error.empty()) throw std::runtime_error("legacy replay archive lookup failed: " + archive_error);
            legacy_record = found;
        }
        if (!found) { out.ok = true; return out; }
        const std::string expected_schema = legacy_record ? "read_only_tool_replay_v1" : "read_only_tool_replay_v2";
        const std::string expected_arguments = legacy_record ? arguments_json : observed.arguments_json;
        if (!stored.is_object() || stored.value("schema", std::string()) != expected_schema ||
                stored.value("profile_id", std::string()) != id.profile_id ||
                stored.value("conversation_id", std::string()) != id.conversation_id ||
                stored.value("branch_id", std::string()) != id.branch_id ||
                stored.value("tool_name", std::string()) != tool_name ||
                stored.value("arguments_bytes", std::string()) != expected_arguments ||
                stored.value("canonical_path", std::string()) != observed.canonical_file_path ||
                stored.value("workspace_root", std::string()) != observed.workspace_root ||
                stored.value("file_sha256", std::string()) != observed.file_sha256 ||
                stored.value("context_bytes", std::string()) != context_bytes ||
                !stored.contains("result_bytes") || !stored.at("result_bytes").is_string() ||
                !stored.value("result_success", false))
            throw std::runtime_error("replay archive record scope or content does not match the request");
        if (target_digest(fs::u8path(observed.canonical_file_path)) != observed.file_sha256)
            throw std::runtime_error("replay target changed during archive lookup");
        out.bytes = stored.at("result_bytes").get<std::string>();
        if (out.bytes.size() > max_record_bytes || !successful_json_result(out.bytes))
            throw std::runtime_error("stored replay result is invalid, failed or exceeds the record limit");
        const std::string result_sha256 = digest(out.bytes);
        if (stored.contains("receipt")) {
            replay_receipt stored_receipt;
            if (!read_receipt(stored.at("receipt"), stored_receipt) ||
                    stored_receipt.request_sha256 != (legacy_record ? legacy_key : observed.request_sha256) ||
                    stored_receipt.file_sha256 != observed.file_sha256 ||
                    stored_receipt.result_sha256 != result_sha256 || !stored_receipt.replayable ||
                    stored_receipt.replayed)
                throw std::runtime_error("stored replay receipt failed integrity validation");
            out.receipt = std::move(stored_receipt);
        } else {
            // Older replay records without receipts remain readable. Synthesize the receipt
            // from their already-validated exact identity and bytes.
            out.receipt.request_sha256 = observed.request_sha256;
            out.receipt.file_sha256 = observed.file_sha256;
            out.receipt.result_sha256 = result_sha256;
            out.receipt.replayable = true;
            out.receipt.receipt_sha256 = receipt_digest(out.receipt.request_sha256,
                    out.receipt.file_sha256, out.receipt.result_sha256, true);
        }
        if (legacy_record && stored.contains("receipt")) {
            out.receipt.request_sha256 = observed.request_sha256;
            out.receipt.receipt_sha256 = receipt_digest(out.receipt.request_sha256,
                    out.receipt.file_sha256, out.receipt.result_sha256, out.receipt.replayable);
        }
        out.ok = true;
        out.hit = true;
        out.replayed = true;
        out.source_id = source_id;
        out.receipt.source_id = source_id;
        out.receipt.replayed = true;
    } catch (const std::exception & e) {
        out.error = e.what();
    }
    return out;
}

bool adapter::record_result(
        const observation & observed,
        const std::string & result_bytes,
        bool successful,
        std::string & source_id,
        std::string & error) {
    source_id.clear();
    error.clear();
    try {
        if (!observed.valid || !observed.scope || observed.tool_name.empty() || observed.file_sha256.size() != 64)
            throw std::runtime_error("a valid pre-execution observation is required");
        const auto configured = policies_.find(observed.tool_name);
        if (configured == policies_.end() || configured->second.workspace_root != observed.workspace_root)
            throw std::runtime_error("pre-execution observation no longer matches an allowlisted tool policy");
        file_guard stable_file(fs::u8path(observed.canonical_file_path));
        const observation current = capture_observation(observed.scope, observed.tool_name,
                observed.arguments_json, observed.canonical_file_path, observed.context_bytes);
        if (!current.valid) throw std::runtime_error("cannot verify pre-execution observation: " + current.error);
        if (current.canonical_file_path != observed.canonical_file_path || current.file_sha256 != observed.file_sha256)
            throw std::runtime_error("file changed between tool dispatch and returned result");
        if (!successful) throw std::runtime_error("failed tool results are not replayable");
        if (result_bytes.size() > max_record_bytes)
            throw std::runtime_error("tool result exceeds the 256 MiB record limit");
        if (!successful_json_result(result_bytes))
            throw std::runtime_error("failed or invalid JSON tool results are not replayable");
        const std::string key = exact_key(observed.scope, observed.tool_name, observed.arguments_json,
                observed.canonical_file_path, observed.file_sha256, observed.workspace_root, observed.context_bytes);
        const std::string result_sha256 = digest(result_bytes);
        replay_receipt receipt;
        receipt.request_sha256 = key;
        receipt.file_sha256 = observed.file_sha256;
        receipt.result_sha256 = result_sha256;
        receipt.replayable = true;
        receipt.receipt_sha256 = receipt_digest(key, observed.file_sha256, result_sha256, true);
        json payload = {
            {"schema", "read_only_tool_replay_v2"},
            {"profile_id", observed.scope.profile_id},
            {"conversation_id", observed.scope.conversation_id},
            {"branch_id", observed.scope.branch_id},
            {"tool_name", observed.tool_name},
            {"arguments_bytes", observed.arguments_json},
            {"canonical_path", observed.canonical_file_path},
            {"workspace_root", observed.workspace_root},
            {"file_sha256", observed.file_sha256},
            {"context_bytes", observed.context_bytes},
            {"result_success", true},
            {"result_bytes", result_bytes},
            {"receipt", serialize_receipt(receipt)},
        };
        if (payload.dump().size() > max_record_bytes) throw std::runtime_error("replay record exceeds the 256 MiB archive limit");
        if (!archive_.append_auxiliary_event(observed.scope, observed.scope.branch_id, "tool",
                "read_only_tool_replay_v2", "success", key, payload, source_id, error))
            throw std::runtime_error("replay archive write failed: " + error);
        receipt.source_id = source_id;
        return true;
    } catch (const std::exception & e) {
        error = e.what();
        source_id.clear();
        return false;
    }
}

bool adapter::record_dispatch_result(
        const observation & observed,
        const std::string & result_bytes,
        bool successful,
        replay_receipt & receipt,
        std::string & error) {
    receipt = {};
    error.clear();
    try {
        if (!observed.valid || !observed.scope || observed.tool_name.empty() ||
                observed.file_sha256.size() != 64 || observed.request_sha256.size() != 64)
            throw std::runtime_error("a valid pre-dispatch observation is required");
        const auto configured = policies_.find(observed.tool_name);
        if (configured == policies_.end() || configured->second.workspace_root != observed.workspace_root)
            throw std::runtime_error("pre-dispatch observation no longer matches an allowlisted tool policy");
        if (result_bytes.size() > max_record_bytes)
            throw std::runtime_error("tool result exceeds the 256 MiB record limit");

        file_guard stable_file(fs::u8path(observed.canonical_file_path));
        const observation current = capture_observation(observed.scope, observed.tool_name,
                observed.arguments_json, observed.canonical_file_path, observed.context_bytes);
        if (!current.valid) throw std::runtime_error("cannot verify pre-dispatch observation: " + current.error);
        if (current.canonical_file_path != observed.canonical_file_path ||
                current.file_sha256 != observed.file_sha256 || current.request_sha256 != observed.request_sha256)
            throw std::runtime_error("file changed between tool dispatch and returned result");

        const bool result_valid = successful && successful_json_result(result_bytes);
        const std::string result_sha256 = digest(result_bytes);
        receipt.request_sha256 = observed.request_sha256;
        receipt.file_sha256 = observed.file_sha256;
        receipt.result_sha256 = result_sha256;
        receipt.replayable = result_valid;
        receipt.receipt_sha256 = receipt_digest(receipt.request_sha256, receipt.file_sha256,
                receipt.result_sha256, receipt.replayable);

        const std::string key = observed.request_sha256;
        json attempt = {
            {"schema", "read_only_tool_attempt_v1"},
            {"profile_id", observed.scope.profile_id},
            {"conversation_id", observed.scope.conversation_id},
            {"branch_id", observed.scope.branch_id},
            {"tool_name", observed.tool_name},
            {"arguments_bytes", observed.arguments_json},
            {"canonical_path", observed.canonical_file_path},
            {"workspace_root", observed.workspace_root},
            {"file_sha256_before", observed.file_sha256},
            {"file_sha256_after", current.file_sha256},
            {"context_bytes", observed.context_bytes},
            {"result_success", result_valid},
            {"replayable", result_valid},
            {"result_bytes", result_bytes},
            {"receipt", serialize_receipt(receipt)},
        };
        std::string attempt_identity = key;
        attempt_identity += ":attempt:" + result_sha256 + (result_valid ? ":success" : ":failure");
        if (attempt.dump().size() > max_record_bytes)
            throw std::runtime_error("tool attempt record exceeds the 256 MiB archive limit");
        std::string attempt_source_id, write_error;
        if (!archive_.append_auxiliary_event(observed.scope, observed.scope.branch_id, "tool",
                "read_only_tool_attempt_v1", result_valid ? "success" : "failure",
                attempt_identity, attempt, attempt_source_id, write_error))
            throw std::runtime_error("tool result journal write failed: " + write_error);

        if (!result_valid) {
            receipt.source_id = attempt_source_id;
            error.clear();
            return true;
        }

        json payload = {
            {"schema", "read_only_tool_replay_v2"},
            {"profile_id", observed.scope.profile_id},
            {"conversation_id", observed.scope.conversation_id},
            {"branch_id", observed.scope.branch_id},
            {"tool_name", observed.tool_name},
            {"arguments_bytes", observed.arguments_json},
            {"canonical_path", observed.canonical_file_path},
            {"workspace_root", observed.workspace_root},
            {"file_sha256", observed.file_sha256},
            {"context_bytes", observed.context_bytes},
            {"result_success", true},
            {"result_bytes", result_bytes},
            {"receipt", serialize_receipt(receipt)},
        };
        if (payload.dump().size() > max_record_bytes)
            throw std::runtime_error("replay record exceeds the 256 MiB archive limit");
        std::string replay_source_id;
        if (!archive_.append_auxiliary_event(observed.scope, observed.scope.branch_id, "tool",
                "read_only_tool_replay_v2", "success", key, payload, replay_source_id, write_error))
            throw std::runtime_error("replay archive write failed: " + write_error);
        receipt.source_id = replay_source_id;
        return true;
    } catch (const std::exception & e) {
        error = e.what();
        receipt = {};
        return false;
    }
}

result adapter::run(
        const server_memory_archive::identity & id,
        const std::string & tool_name,
        const std::string & arguments_json,
        const std::string & resolved_file_path,
        const std::function<std::string()> & execute,
        const std::string & context_bytes) {
    result out;
    try {
        const auto configured = policies_.find(tool_name);
        if (configured == policies_.end()) throw std::runtime_error("tool is not registered as a read-only local-file operation");
        if (!id) throw std::runtime_error("replay requires profile, conversation and branch identity");
        if (!execute) throw std::runtime_error("live dispatcher callback is required");
        if (arguments_json.empty() || arguments_json.size() > max_record_bytes)
            throw std::runtime_error("tool arguments are empty or exceed the 256 MiB record limit");

        // Parse without coercion, reject duplicate keys, then canonicalize the
        // JSON object and its registered path for a stable replay identity.
        const json args = json::parse(arguments_json);
        const bool duplicate_key = duplicate_key_scan(arguments_json).has_duplicates();
        if (!args.is_object() || !args.contains(configured->second.path_argument) ||
                !args.at(configured->second.path_argument).is_string() || duplicate_key)
            throw std::runtime_error("tool arguments do not contain the registered single file path");
        for (auto it = args.begin(); it != args.end(); ++it) {
            if (configured->second.allowed_arguments.count(it.key()) == 0)
                throw std::runtime_error("tool arguments contain an unregistered or ambiguous operation field");
        }
        const std::string requested = args.at(configured->second.path_argument).get<std::string>();
        if (requested.empty()) throw std::runtime_error("registered file path argument is empty");
        const std::string canonical_path = canonical_replay_target(resolved_file_path,
                configured->second.workspace_root, configured->second.allow_directory);
        fs::path requested_path = fs::u8path(requested);
        if (!requested_path.is_absolute()) requested_path = fs::u8path(configured->second.workspace_root) / requested_path;
        const std::string canonical_argument = canonical_replay_target(requested_path.u8string(),
                configured->second.workspace_root, configured->second.allow_directory);
        if (canonical_argument != canonical_path) throw std::runtime_error("resolved replay path does not match the tool argument");
        const std::string canonical_args = canonical_arguments(args, configured->second.path_argument, canonical_path);
        if (canonical_args.size() > max_record_bytes)
            throw std::runtime_error("canonical tool arguments exceed the 256 MiB record limit");
        file_guard stable_file(fs::u8path(canonical_path));

        // Check identity before and after the archive read. A changed file is
        // never served from cache; archive read/integrity errors are not misses.
        const std::string before_lookup = target_digest(fs::u8path(canonical_path));
        const std::string key = exact_key(id, tool_name, canonical_args, canonical_path, before_lookup,
                configured->second.workspace_root, context_bytes);
        const std::string legacy_key = legacy_exact_key(id, tool_name, arguments_json, canonical_path, before_lookup,
                configured->second.workspace_root, context_bytes);
        dispatch_turn turn;
        std::string turn_error;
        if (!turn.acquire(key, std::chrono::minutes(5), turn_error))
            throw std::runtime_error("read-only tool dispatch serialization failed: " + turn_error);
        json stored;
        std::string source_id, archive_error;
        bool legacy_record = false;
        bool found = archive_.get_auxiliary_event(id, id.branch_id, "read_only_tool_replay_v2", key,
                stored, source_id, archive_error);
        if (!archive_error.empty()) throw std::runtime_error("replay archive lookup failed: " + archive_error);
        if (!found && legacy_key != key) {
            found = archive_.get_auxiliary_event(id, id.branch_id, "read_only_tool_replay_v1", legacy_key,
                    stored, source_id, archive_error);
            if (!archive_error.empty()) throw std::runtime_error("legacy replay archive lookup failed: " + archive_error);
            legacy_record = found;
        }
        if (found) {
            const std::string expected_schema = legacy_record ? "read_only_tool_replay_v1" : "read_only_tool_replay_v2";
            const std::string expected_arguments = legacy_record ? arguments_json : canonical_args;
            if (!stored.is_object() || stored.value("schema", std::string()) != expected_schema ||
                    stored.value("profile_id", std::string()) != id.profile_id ||
                    stored.value("conversation_id", std::string()) != id.conversation_id ||
                    stored.value("branch_id", std::string()) != id.branch_id ||
                    stored.value("tool_name", std::string()) != tool_name ||
                    stored.value("arguments_bytes", std::string()) != expected_arguments ||
                    stored.value("canonical_path", std::string()) != canonical_path ||
                    stored.value("workspace_root", std::string()) != configured->second.workspace_root ||
                    stored.value("file_sha256", std::string()) != before_lookup ||
                    stored.value("context_bytes", std::string()) != context_bytes ||
                    !stored.contains("result_bytes") || !stored.at("result_bytes").is_string() ||
                    !stored.value("result_success", false))
                throw std::runtime_error("replay archive record scope or content does not match the request");
            const std::string after_lookup = target_digest(fs::u8path(canonical_path));
            if (after_lookup != before_lookup) throw std::runtime_error("replay target changed during archive lookup");
            out.bytes = stored.at("result_bytes").get<std::string>();
            if (out.bytes.size() > max_record_bytes || !successful_json_result(out.bytes))
                throw std::runtime_error("stored replay result is invalid, failed or exceeds the record limit");
            if (stored.contains("receipt")) {
                replay_receipt stored_receipt;
                const std::string expected_request = legacy_record ? legacy_key : key;
                const std::string result_hash = digest(out.bytes);
                if (!read_receipt(stored.at("receipt"), stored_receipt) ||
                        stored_receipt.request_sha256 != expected_request ||
                        stored_receipt.file_sha256 != before_lookup ||
                        stored_receipt.result_sha256 != result_hash || !stored_receipt.replayable ||
                        stored_receipt.replayed)
                    throw std::runtime_error("stored replay receipt failed integrity validation");
            }
            out.ok = true;
            out.replayed = true;
            out.source_id = source_id;
            out.receipt.request_sha256 = key;
            out.receipt.file_sha256 = before_lookup;
            out.receipt.result_sha256 = digest(out.bytes);
            out.receipt.replayable = true;
            out.receipt.replayed = true;
            out.receipt.receipt_sha256 = receipt_digest(key, before_lookup,
                    out.receipt.result_sha256, true);
            out.receipt.source_id = source_id;
            return out;
        }

        // A host call must be bracketed by matching file hashes. If a writer
        // changes the file while the live read is in progress, return the live
        // result but do not record it for future replay.
        out.bytes = execute();
        if (out.bytes.size() > max_record_bytes) throw std::runtime_error("tool result exceeds the 256 MiB record limit");
        const bool successful = successful_json_result(out.bytes);
        const std::string after_execute = target_digest(fs::u8path(canonical_path));
        const bool unchanged = after_execute == before_lookup;
        out.receipt.request_sha256 = key;
        out.receipt.file_sha256 = before_lookup;
        out.receipt.result_sha256 = digest(out.bytes);
        out.receipt.replayable = successful && unchanged;
        out.receipt.receipt_sha256 = receipt_digest(key, before_lookup,
                out.receipt.result_sha256, out.receipt.replayable);

        // Journal both successful and failed native reads before returning.
        // Only a successful result with an unchanged target gets the replay
        // record consumed by lookup(); attempt records are never replayed.
        const std::string attempt_key = key + ":attempt:" + digest(out.bytes);
        json attempt = {
            {"schema", "read_only_tool_attempt_v1"},
            {"profile_id", id.profile_id},
            {"conversation_id", id.conversation_id},
            {"branch_id", id.branch_id},
            {"tool_name", tool_name},
            {"arguments_bytes", arguments_json},
            {"canonical_path", canonical_path},
            {"workspace_root", configured->second.workspace_root},
            {"file_sha256_before", before_lookup},
            {"file_sha256_after", after_execute},
            {"context_bytes", context_bytes},
            {"result_success", successful},
            {"replayable", successful && unchanged},
            {"result_bytes", out.bytes},
            {"receipt", serialize_receipt(out.receipt)},
        };
        if (attempt.dump().size() > max_record_bytes) throw std::runtime_error("tool attempt record exceeds the 256 MiB archive limit");
        std::string write_error, attempt_source_id;
        if (!archive_.append_auxiliary_event(id, id.branch_id, "tool", "read_only_tool_attempt_v1",
                successful ? "success" : "failure", attempt_key, attempt, attempt_source_id, write_error))
            throw std::runtime_error("tool result journal write failed: " + write_error);
        if (!successful || !unchanged) {
            out.ok = true;
            out.source_id = attempt_source_id;
            out.receipt.source_id = attempt_source_id;
            return out;
        }

        json payload = {
            {"schema", "read_only_tool_replay_v2"},
            {"profile_id", id.profile_id},
            {"conversation_id", id.conversation_id},
            {"branch_id", id.branch_id},
            {"tool_name", tool_name},
            {"arguments_bytes", canonical_args},
            {"canonical_path", canonical_path},
            {"workspace_root", configured->second.workspace_root},
            {"file_sha256", before_lookup},
            {"context_bytes", context_bytes},
            {"result_success", true},
            {"result_bytes", out.bytes},
            {"receipt", serialize_receipt(out.receipt)},
        };
        if (payload.dump().size() > max_record_bytes) throw std::runtime_error("replay record exceeds the 256 MiB archive limit");
        if (!archive_.append_auxiliary_event(id, id.branch_id, "tool", "read_only_tool_replay_v2", "success", key,
                payload, source_id, write_error))
            throw std::runtime_error("replay archive write failed: " + write_error);
        out.ok = true;
        out.source_id = source_id;
        out.receipt.source_id = source_id;
    } catch (const std::exception & e) {
        out.error = e.what();
        out.ok = false;
        out.bytes.clear();
    }
    return out;
}

} // namespace server_tool_replay
