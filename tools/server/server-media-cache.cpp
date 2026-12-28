#include "server-media-cache.h"

#include "hash/hash.h"
#include "hash/sha256/sha256.h"
#include "miniz.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <system_error>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace server_media_cache {

namespace fs = std::filesystem;

namespace {

// Entry file layout, little endian, fixed size:
//   magic u32 | schema u32 | encoder hex[64] | content hex[64]
//   chunk_type u32 | ordinal u32
//   n_tokens u64 | n_embd u64 | payload_bytes u64 | stored_bytes u64
//   codec u32 | reserved u32 | payload_sha256[32]
//   payload bytes (deflate-compressed when codec == 1)
constexpr uint32_t entry_magic = 0x314d444d; // "MDM1"
constexpr uint32_t entry_schema = 1;
constexpr uint32_t codec_stored = 0;
constexpr uint32_t codec_deflate = 1;
constexpr size_t   k_zlib_chunk_bytes = 64u * 1024u * 1024u;

// Chunked zlib deflate using mz_stream so entries above 4 GiB never truncate
// Windows' 32-bit mz_ulong. Returns false if compression fails or cannot beat
// the raw payload size strictly.
bool deflate_bytes_chunked(const unsigned char * src, uint64_t src_len,
        std::vector<unsigned char> & out) {
    out.clear();
    if (src_len <= 1) return false;
    mz_stream s{};
    if (mz_deflateInit(&s, 6) != MZ_OK) return false;
    std::array<unsigned char, 256u * 1024u> scratch{};
    uint64_t in_pos = 0;
    int rc = MZ_OK;
    while (rc != MZ_STREAM_END) {
        if (s.avail_in == 0 && in_pos < src_len) {
            const uint64_t rem = src_len - in_pos;
            const unsigned chunk = static_cast<unsigned>(std::min<uint64_t>(rem, k_zlib_chunk_bytes));
            s.next_in = src + in_pos;
            s.avail_in = chunk;
            in_pos += chunk;
        }
        s.next_out = scratch.data();
        s.avail_out = static_cast<unsigned>(scratch.size());
        const int flush = (in_pos == src_len && s.avail_in == 0) ? MZ_FINISH : MZ_NO_FLUSH;
        rc = mz_deflate(&s, flush);
        if (rc != MZ_OK && rc != MZ_STREAM_END) {
            mz_deflateEnd(&s);
            out.clear();
            return false;
        }
        const size_t produced = scratch.size() - static_cast<size_t>(s.avail_out);
        if (produced > 0) {
            if (out.size() >= src_len || produced > src_len - out.size() - 1) {
                mz_deflateEnd(&s);
                out.clear();
                return false;
            }
            out.insert(out.end(), scratch.data(), scratch.data() + produced);
        }
    }
    const int end_rc = mz_deflateEnd(&s);
    if (end_rc != MZ_OK || in_pos != src_len || s.avail_in != 0 || out.size() >= src_len) {
        out.clear();
        return false;
    }
    return true;
}

// Chunked zlib inflate using mz_stream so entries above 4 GiB never truncate
// Windows' 32-bit mz_ulong.
bool inflate_bytes_chunked(const unsigned char * src, uint64_t src_len,
        unsigned char * dst, uint64_t dst_len) {
    mz_stream s{};
    if (mz_inflateInit(&s) != MZ_OK) return false;
    uint64_t in_pos = 0;
    uint64_t out_pos = 0;
    int rc = MZ_OK;
    while (rc != MZ_STREAM_END) {
        if (s.avail_in == 0 && in_pos < src_len) {
            const uint64_t rem = src_len - in_pos;
            const unsigned chunk = static_cast<unsigned>(std::min<uint64_t>(rem, k_zlib_chunk_bytes));
            s.next_in = src + in_pos;
            s.avail_in = chunk;
            in_pos += chunk;
        }
        if (s.avail_out == 0 && out_pos < dst_len) {
            const uint64_t rem = dst_len - out_pos;
            const unsigned chunk = static_cast<unsigned>(std::min<uint64_t>(rem, k_zlib_chunk_bytes));
            s.next_out = dst + out_pos;
            s.avail_out = chunk;
            out_pos += chunk;
        }
        const uint64_t prev_in = s.avail_in;
        const uint64_t prev_out = s.avail_out;
        rc = mz_inflate(&s, MZ_NO_FLUSH);
        if (rc != MZ_OK && rc != MZ_STREAM_END) {
            mz_inflateEnd(&s);
            return false;
        }
        if (rc == MZ_OK && s.avail_in == prev_in && s.avail_out == prev_out) {
            mz_inflateEnd(&s);
            return false;
        }
    }
    const uint64_t final_out = out_pos - static_cast<uint64_t>(s.avail_out);
    const int end_rc = mz_inflateEnd(&s);
    return end_rc == MZ_OK && in_pos == src_len && s.avail_in == 0 && final_out == dst_len;
}
constexpr size_t id_hex_bytes = 64;
constexpr size_t entry_header_bytes = 4 + 4 + id_hex_bytes + id_hex_bytes + 4 + 4 +
        8 + 8 + 8 + 8 + 4 + 4 + 32;

bool is_hex64(const std::string & value) {
    if (value.size() != id_hex_bytes) return false;
    return value.find_first_not_of("0123456789abcdef") == std::string::npos;
}

void put_u32(unsigned char * out, uint32_t value) {
    for (unsigned i = 0; i < 4; ++i) out[i] = static_cast<unsigned char>(value >> (8 * i));
}

void put_u64(unsigned char * out, uint64_t value) {
    for (unsigned i = 0; i < 8; ++i) out[i] = static_cast<unsigned char>(value >> (8 * i));
}

uint32_t get_u32(const unsigned char * in) {
    uint32_t value = 0;
    for (unsigned i = 0; i < 4; ++i) value |= uint32_t(in[i]) << (8 * i);
    return value;
}

uint64_t get_u64(const unsigned char * in) {
    uint64_t value = 0;
    for (unsigned i = 0; i < 8; ++i) value |= uint64_t(in[i]) << (8 * i);
    return value;
}

// The cache root may exceed MAX_PATH; every file operation goes through the
// extended-length form on Windows, like the snapshot policy does.
fs::path io_path(const fs::path & path) {
#if defined(_WIN32)
    auto absolute = fs::absolute(path);
    absolute.make_preferred();
    const auto value = absolute.native();
    if (value.rfind(L"\\\\?\\", 0) == 0) return absolute;
    if (value.rfind(L"\\\\", 0) == 0) return fs::path(std::wstring(L"\\\\?\\UNC\\") + value.substr(2));
    return fs::path(std::wstring(L"\\\\?\\") + value);
#else
    return path;
#endif
}

bool flush_file(const fs::path & path) {
#if defined(_WIN32)
    HANDLE h = CreateFileW(io_path(path).c_str(), GENERIC_READ | GENERIC_WRITE,
            FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    const bool ok = FlushFileBuffers(h) != 0;
    CloseHandle(h);
    return ok;
#else
    (void) path;
    return true;
#endif
}

bool replace_file(const fs::path & from, const fs::path & to) {
#if defined(_WIN32)
    return MoveFileExW(io_path(from).c_str(), io_path(to).c_str(),
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
    std::error_code ec;
    fs::rename(from, to, ec);
    return !ec;
#endif
}

std::string random_suffix() {
    static std::atomic<uint64_t> sequence{0};
#if defined(_WIN32)
    return std::to_string(GetCurrentProcessId()) + "-" + std::to_string(++sequence);
#else
    return "0-" + std::to_string(++sequence);
#endif
}

std::string digest_hex(const void * data, size_t bytes) {
    const auto digest = hash_sha256(data, bytes);
    static constexpr char digits[] = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (unsigned char value : digest) {
        out += digits[value >> 4];
        out += digits[value & 15];
    }
    return out;
}

} // namespace

bool chunk_key::valid() const {
    if (!is_hex64(encoder_id) || !is_hex64(content_id)) return false;
    if (n_tokens == 0 || n_embd == 0) return false;
    if (n_tokens > (std::numeric_limits<uint64_t>::max)() / n_embd) return false;
    const uint64_t floats = n_tokens * n_embd;
    return max_entry_bytes == 0 || floats <= max_entry_bytes / sizeof(float);
}

std::string chunk_key::hex() const {
    const std::string canonical = "media-cache-v2\n" + encoder_id + "\n" + content_id + "\n" +
            std::to_string(chunk_type) + "\n" + std::to_string(ordinal) + "\n" +
            std::to_string(n_tokens) + "\n" + std::to_string(n_embd) + "\n" + geometry;
    return digest_hex(canonical.data(), canonical.size());
}

std::string encoder_identity(const std::string & encoder_path) {
    if (encoder_path.empty()) return {};
    std::error_code ec;
    const auto path = fs::absolute(fs::u8path(encoder_path), ec);
    const uint64_t size = fs::file_size(path, ec);

    // 9.3 - strong content identity: a streaming SHA-256 over the ENTIRE
    // encoder file. Head/tail sampling (the previous scheme) missed
    // same-size/same-timestamp mid-file rewrites. The file is streamed in
    // bounded chunks (never held whole in RAM), and production callers
    // compute this once per loaded context and cache it for the context
    // lifetime, so multi-GB encoders are not re-read per observation.
    // Because the identity describes the file that fed the loaded encoder
    // pipeline at load/first use, it is tied to the actually loaded model:
    // a later on-disk rewrite does not relabel embeddings the loaded
    // encoder produced, and a reload re-derives the identity.
    sha256_t state{};
    sha256_init(&state);
    std::ifstream file(path, std::ios::binary);
    if (file) {
        // Heap buffer: a 1 MiB stack array can overflow caller thread stacks.
        std::vector<char> buffer(1024u * 1024u);
        while (file) {
            file.read(buffer.data(), std::streamsize(buffer.size()));
            const std::streamsize got = file.gcount();
            if (got > 0) sha256_update(&state, reinterpret_cast<const unsigned char *>(buffer.data()), size_t(got));
        }
    }
    std::array<uint8_t, 32> digest_bytes{};
    sha256_final(&state, digest_bytes.data());
    const std::string full_hash = digest_hex(digest_bytes.data(), digest_bytes.size());
    const std::string canonical = "media-encoder-v2\n" + path.generic_u8string() + "\n" +
            std::to_string(size) + "\n" + full_hash;
    return digest_hex(canonical.data(), canonical.size());
}

json status::to_json() const {
    return {
        {"dir", dir},
        {"ssd_limit_bytes", ssd_limit_bytes},
        {"ssd_bytes", ssd_bytes},
        {"ssd_entries", ssd_entries},
        {"memory_limit_bytes", memory_limit_bytes},
        {"memory_target_bytes", memory_target_bytes},
        {"memory_bytes", memory_bytes},
        {"memory_entries", memory_entries},
        {"hits", hits},
        {"misses", misses},
        {"memory_hits", memory_hits},
        {"stores", stores},
        {"evictions", evictions},
        {"errors", errors},
        {"stored_payload_bytes", stored_payload_bytes},
        {"stored_disk_bytes", stored_disk_bytes},
    };
}

cache::cache(config cfg) : cfg_(std::move(cfg)) {
    try {
        if (cfg_.ssd_dir.empty()) return;
        std::error_code ec;
        fs::create_directories(io_path(fs::u8path(cfg_.ssd_dir)), ec);
        if (ec) return;
        std::lock_guard<std::mutex> lock(mutex_);
        publish_schema_marker_locked();
        enabled_ = true;
    } catch (...) {
        enabled_ = false;
    }
}

cache::~cache() = default;

uint64_t cache::available_disk_locked() const {
    if (cfg_.available_disk) return cfg_.available_disk();
    std::error_code ec;
    const auto space = fs::space(fs::u8path(cfg_.ssd_dir), ec);
    return ec ? 0 : space.available;
}

uint64_t cache::available_ram_locked() const {
    return cfg_.available_ram ? cfg_.available_ram() : 0;
}

uint64_t cache::process_ram_locked() const {
    return cfg_.process_ram ? cfg_.process_ram() : 0;
}

void cache::publish_schema_marker_locked() {
    // Self-describing marker: when the environment lockfile (1159) lands it
    // should reference this directory and schema version. A schema change
    // makes old entries unreachable instead of silently serving stale rows.
    const fs::path dir = fs::u8path(cfg_.ssd_dir);
    const fs::path marker = dir / schema_marker_name;
    const json value = {
        {"schema", schema},
        {"key_scheme", "sha256(encoder_id,content_id,chunk_type,ordinal,n_tokens,n_embd)"},
        {"entry_format", "media-embedding-v1"},
        {"embedding_codec", "deflate-miniz"},
        {"directory", directory_name},
    };
    std::error_code ec;
    if (fs::exists(marker, ec)) {
        try {
            std::ifstream in(io_path(marker), std::ios::binary);
            json existing;
            in >> existing;
            if (existing == value) return;
        } catch (...) {
        }
    }
    const fs::path temp = dir / (std::string(schema_marker_name) + ".tmp-" + random_suffix());
    {
        std::ofstream out(io_path(temp), std::ios::binary | std::ios::trunc);
        if (!out) return;
        const auto bytes = value.dump(2);
        out.write(bytes.data(), std::streamsize(bytes.size()));
        out.flush();
        if (!out) {
            std::error_code ignored;
            fs::remove(temp, ignored);
            return;
        }
    }
    flush_file(temp);
    std::error_code ignored;
    if (!replace_file(temp, marker)) fs::remove(temp, ignored);
}

void cache::memory_trim_locked(uint64_t target) {
    while (memory_bytes_ > target && !memory_order_.empty()) {
        const std::string victim = memory_order_.back();
        memory_order_.pop_back();
        const auto it = memory_.find(victim);
        if (it == memory_.end()) continue;
        memory_bytes_ -= it->second.rows.size() * sizeof(float);
        memory_.erase(it);
    }
}

void cache::memory_insert_locked(const std::string & key, std::vector<float> rows) {
    const uint64_t bytes = rows.size() * sizeof(float);
    if (bytes == 0 || bytes > cfg_.memory_limit_bytes) return;

    rebalance_memory_locked();
    if (bytes > memory_target_ && memory_target_ < memory_cap_) {
        // Grow lazily: only when an entry actually needs the room, one step
        // at a time, and never beyond the pressure-derived cap.
        const uint64_t needed = memory_bytes_ + bytes;
        memory_target_ = std::min(memory_cap_, std::max(needed, memory_target_ + memory_grow_step_bytes));
    }
    if (bytes > memory_target_) return; // SSD remains the only copy

    const auto existing = memory_.find(key);
    if (existing != memory_.end()) {
        memory_bytes_ -= existing->second.rows.size() * sizeof(float);
        memory_order_.erase(existing->second.order);
        memory_.erase(existing);
    }
    memory_order_.push_front(key);
    memory_entry entry{std::move(rows), memory_order_.begin()};
    memory_bytes_ += bytes;
    memory_.emplace(key, std::move(entry));
    memory_trim_locked(memory_target_);
}

void cache::rebalance_memory_locked() {
    uint64_t cap = cfg_.memory_limit_bytes;
    if (cfg_.process_limit_bytes) {
        const uint64_t resident = process_ram_locked();
        cap = std::min(cap, resident < cfg_.process_limit_bytes ? cfg_.process_limit_bytes - resident : 0);
    }
    if (cfg_.ram_floor_bytes) {
        const uint64_t available = available_ram_locked();
        cap = std::min(cap, available > cfg_.ram_floor_bytes ? available - cfg_.ram_floor_bytes : 0);
    }
    memory_cap_ = cap;
    if (memory_target_ > memory_cap_) {
        memory_target_ = memory_cap_;
        memory_trim_locked(memory_target_);
    }
}

cache::flight_outcome cache::run_single_flight(const chunk_key & key, const std::function<bool()> & work) {
    const std::string flight_key = key.hex();
    std::shared_ptr<flight_state> flight;
    bool leader = false;
    {
        std::lock_guard<std::mutex> lock(flights_mu_);
        auto it = flights_.find(flight_key);
        if (it != flights_.end()) {
            flight = it->second;
        } else {
            flight = std::make_shared<flight_state>();
            flights_.emplace(flight_key, flight);
            leader = true;
        }
    }
    if (!leader) {
        std::unique_lock<std::mutex> lock(flight->mu);
        flight->cv.wait(lock, [&] { return flight->done; });
        return flight->ok ? flight_outcome::follower_shared_ok
                          : flight_outcome::follower_shared_failed;
    }
    bool ok = false;
    try {
        ok = work && work();
    } catch (...) {
        ok = false;
    }
    {
        std::lock_guard<std::mutex> lock(flight->mu);
        flight->ok = ok;
        flight->done = true;
    }
    {
        // Cleanup before waking followers: the entry (if work stored one) is
        // already visible to fresh lookups, and a failure leaves the key
        // free for the next attempt instead of wedging it forever.
        std::lock_guard<std::mutex> lock(flights_mu_);
        auto it = flights_.find(flight_key);
        if (it != flights_.end() && it->second == flight) flights_.erase(it);
    }
    flight->cv.notify_all();
    return ok ? flight_outcome::leader_ran_ok : flight_outcome::leader_ran_failed;
}

void cache::rebalance_memory() {
    std::lock_guard<std::mutex> lock(mutex_);
    rebalance_memory_locked();
}

void cache::scan_ssd_locked() {
    ssd_bytes_ = 0;
    ssd_scanned_ = true;
    if (!enabled_) return;
    std::error_code ec;
    fs::directory_iterator it(io_path(fs::u8path(cfg_.ssd_dir)), ec);
    if (ec) return;
    for (const auto & entry : it) {
        if (!entry.is_regular_file(ec)) continue;
        const auto name = entry.path().filename().u8string();
        if (name.size() != id_hex_bytes + 4 || name.compare(name.size() - 4, 4, ".bin") != 0) continue;
        const uint64_t bytes = entry.file_size(ec);
        if (ec) {
            ec.clear();
            continue;
        }
        ssd_bytes_ += bytes;
    }
}

void cache::evict_ssd_locked(uint64_t incoming, const std::string & keep_name) {
    if (!enabled_) return;
    if (!ssd_scanned_) scan_ssd_locked();
    if (cfg_.ssd_limit_bytes == 0 || ssd_bytes_ + incoming <= cfg_.ssd_limit_bytes) return;

    struct candidate {
        fs::path path;
        uint64_t bytes;
        fs::file_time_type stamp;
    };
    std::vector<candidate> candidates;
    {
        // Collect under the iteration handle, delete only after it is closed.
        std::error_code ec;
        fs::directory_iterator it(io_path(fs::u8path(cfg_.ssd_dir)), ec);
        if (ec) return;
        for (const auto & entry : it) {
            if (candidates.size() >= max_scan_entries) break;
            if (!entry.is_regular_file(ec)) continue;
            const auto name = entry.path().filename().u8string();
            if (name.size() != id_hex_bytes + 4 || name.compare(name.size() - 4, 4, ".bin") != 0) continue;
            if (name == keep_name) continue;
            const uint64_t bytes = entry.file_size(ec);
            if (ec) {
                ec.clear();
                continue;
            }
            candidates.push_back({entry.path(), bytes, entry.last_write_time(ec)});
            ec.clear();
        }
    }
    std::sort(candidates.begin(), candidates.end(), [](const auto & a, const auto & b) {
        return a.stamp < b.stamp;
    });
    std::error_code ec;
    for (const auto & victim : candidates) {
        if (ssd_bytes_ + incoming <= cfg_.ssd_limit_bytes) break;
        if (!fs::remove(io_path(victim.path), ec) || ec) {
            ec.clear();
            continue;
        }
        ssd_bytes_ = ssd_bytes_ > victim.bytes ? ssd_bytes_ - victim.bytes : 0;
        ++evictions_;
    }
}

bool cache::read_entry_locked(const std::string & key_hex, const chunk_key & key, std::vector<float> & rows) {
    if (!enabled_) return false;
    const fs::path path = fs::u8path(cfg_.ssd_dir) / (key_hex + ".bin");
    std::ifstream in(io_path(path), std::ios::binary);
    if (!in) return false;

    std::array<unsigned char, entry_header_bytes> header{};
    in.read(reinterpret_cast<char *>(header.data()), std::streamsize(header.size()));
    if (in.gcount() != std::streamsize(header.size())) return false;

    const uint32_t magic = get_u32(header.data());
    const uint32_t stored_schema = get_u32(header.data() + 4);
    if (magic != entry_magic || stored_schema != entry_schema) return false;

    chunk_key stored;
    stored.encoder_id.assign(reinterpret_cast<const char *>(header.data() + 8), id_hex_bytes);
    stored.content_id.assign(reinterpret_cast<const char *>(header.data() + 8 + id_hex_bytes), id_hex_bytes);
    size_t offset = 8 + 2 * id_hex_bytes;
    stored.chunk_type = get_u32(header.data() + offset); offset += 4;
    stored.ordinal = get_u32(header.data() + offset); offset += 4;
    stored.n_tokens = get_u64(header.data() + offset); offset += 8;
    stored.n_embd = get_u64(header.data() + offset); offset += 8;
    const uint64_t payload_bytes = get_u64(header.data() + offset); offset += 8;
    const uint64_t stored_bytes = get_u64(header.data() + offset); offset += 8;
    const uint32_t codec = get_u32(header.data() + offset); offset += 4;
    offset += 4; // reserved
    std::array<unsigned char, 32> payload_sha{};
    std::memcpy(payload_sha.data(), header.data() + offset, payload_sha.size());

    // The header must describe exactly the requested key; a truncated,
    // mixed-up or colliding file is a miss, never a wrong embedding.
    if (!stored.valid() || stored.hex() != key_hex || stored.encoder_id != key.encoder_id ||
            stored.content_id != key.content_id || stored.chunk_type != key.chunk_type ||
            stored.ordinal != key.ordinal || stored.n_tokens != key.n_tokens || stored.n_embd != key.n_embd) {
        return false;
    }
    if (stored.n_tokens == 0 || stored.n_embd == 0 ||
            stored.n_tokens > std::numeric_limits<uint64_t>::max() / sizeof(float) / stored.n_embd) {
        return false;
    }
    const uint64_t expected_payload = stored.n_tokens * stored.n_embd * sizeof(float);
    if (payload_bytes != expected_payload || (max_entry_bytes > 0 && payload_bytes > max_entry_bytes)) return false;
    if (stored_bytes == 0 || stored_bytes > payload_bytes) return false;
    if (codec != codec_stored && codec != codec_deflate) return false;
    if (codec == codec_stored && stored_bytes != payload_bytes) return false;

    std::vector<unsigned char> compressed(static_cast<size_t>(stored_bytes));
    in.read(reinterpret_cast<char *>(compressed.data()), std::streamsize(compressed.size()));
    if (in.gcount() != std::streamsize(compressed.size())) return false;

    std::vector<unsigned char> payload;
    if (codec == codec_deflate) {
        payload.resize(size_t(payload_bytes));
        if (!inflate_bytes_chunked(compressed.data(), stored_bytes, payload.data(), payload_bytes)) {
            return false;
        }
    } else {
        payload = std::move(compressed);
    }

    // Hash the stored bytes and compare with the recorded digest: a
    // theoretical SHA-256 collision becomes a detected miss.
    const auto actual = hash_sha256(payload.data(), payload.size());
    if (std::memcmp(actual.data(), payload_sha.data(), payload_sha.size()) != 0) return false;

    rows.resize(size_t(stored.n_tokens * stored.n_embd));
    std::memcpy(rows.data(), payload.data(), size_t(payload_bytes));

    std::error_code ec;
    fs::last_write_time(io_path(path), fs::file_time_type::clock::now(), ec); // LRU touch
    return true;
}

void cache::write_entry_locked(const std::string & key_hex, const chunk_key & key,
        const float * rows, size_t n_floats) {
    if (!enabled_) return;
    if (n_floats > std::numeric_limits<uint64_t>::max() / sizeof(float)) return;
    const uint64_t payload_bytes = uint64_t(n_floats) * sizeof(float);
    if (payload_bytes == 0 || (max_entry_bytes > 0 && payload_bytes > max_entry_bytes)) return;

    // Stream-compress via mz_stream so entries above 4 GiB never truncate
    // Windows' 32-bit mz_ulong; store raw when deflate does not shrink.
    std::vector<unsigned char> compressed;
    uint32_t codec = codec_stored;
    if (deflate_bytes_chunked(reinterpret_cast<const unsigned char *>(rows), payload_bytes, compressed)) {
        codec = codec_deflate;
    } else {
        compressed.resize(size_t(payload_bytes));
        std::memcpy(compressed.data(), rows, size_t(payload_bytes));
    }
    const uint64_t stored_bytes = uint64_t(compressed.size());

    if (cfg_.ssd_limit_bytes > 0 && stored_bytes > cfg_.ssd_limit_bytes) return;
    if (cfg_.disk_reserve_bytes > 0) {
        const uint64_t available = available_disk_locked();
        if (available <= stored_bytes || available - stored_bytes < cfg_.disk_reserve_bytes) {
            return; // never eat the snapshot reserve
        }
    }

    if (cfg_.ssd_limit_bytes > 0) {
        evict_ssd_locked(stored_bytes, key_hex + ".bin");
        if (ssd_bytes_ + stored_bytes > cfg_.ssd_limit_bytes) return;
    }

    const fs::path dir = fs::u8path(cfg_.ssd_dir);
    const fs::path final_path = dir / (key_hex + ".bin");
    const fs::path temp_path = dir / (key_hex + ".bin.tmp-" + random_suffix());

    std::array<unsigned char, entry_header_bytes> header{};
    put_u32(header.data(), entry_magic);
    put_u32(header.data() + 4, entry_schema);
    std::memcpy(header.data() + 8, key.encoder_id.data(), id_hex_bytes);
    std::memcpy(header.data() + 8 + id_hex_bytes, key.content_id.data(), id_hex_bytes);
    size_t offset = 8 + 2 * id_hex_bytes;
    put_u32(header.data() + offset, key.chunk_type); offset += 4;
    put_u32(header.data() + offset, key.ordinal); offset += 4;
    put_u64(header.data() + offset, key.n_tokens); offset += 8;
    put_u64(header.data() + offset, key.n_embd); offset += 8;
    put_u64(header.data() + offset, payload_bytes); offset += 8;
    put_u64(header.data() + offset, stored_bytes); offset += 8;
    put_u32(header.data() + offset, codec); offset += 4;
    put_u32(header.data() + offset, 0); offset += 4;
    const auto payload_sha = hash_sha256(rows, size_t(payload_bytes));
    std::memcpy(header.data() + offset, payload_sha.data(), payload_sha.size());

    {
        std::ofstream out(io_path(temp_path), std::ios::binary | std::ios::trunc);
        if (!out) return;
        out.write(reinterpret_cast<const char *>(header.data()), std::streamsize(header.size()));
        out.write(reinterpret_cast<const char *>(compressed.data()), std::streamsize(compressed.size()));
        out.flush();
        if (!out) {
            std::error_code ignored;
            fs::remove(temp_path, ignored);
            return;
        }
    }
    if (!flush_file(temp_path)) {
        std::error_code ignored;
        fs::remove(temp_path, ignored);
        return;
    }

    std::error_code ec;
    const uint64_t previous_bytes = fs::exists(final_path, ec) ? fs::file_size(final_path, ec) : 0;
    if (!replace_file(temp_path, final_path)) {
        std::error_code ignored;
        fs::remove(temp_path, ignored);
        return;
    }
    if (previous_bytes) ssd_bytes_ = ssd_bytes_ > previous_bytes ? ssd_bytes_ - previous_bytes : 0;
    ssd_bytes_ += stored_bytes;
    ssd_scanned_ = true;
    ++stores_;
    stored_payload_bytes_ += payload_bytes;
    stored_disk_bytes_ += stored_bytes;
}

bool cache::lookup(const chunk_key & key, std::vector<float> & rows) {
    if (!key.valid()) return false;
    const std::string key_hex = key.hex();
    std::lock_guard<std::mutex> lock(mutex_);
    rebalance_memory_locked();

    const auto hit = memory_.find(key_hex);
    if (hit != memory_.end()) {
        memory_order_.splice(memory_order_.begin(), memory_order_, hit->second.order);
        rows = hit->second.rows;
        ++hits_;
        ++memory_hits_;
        return true;
    }

    std::vector<float> loaded;
    if (read_entry_locked(key_hex, key, loaded)) {
        memory_insert_locked(key_hex, loaded);
        rows = std::move(loaded);
        ++hits_;
        return true;
    }
    ++misses_;
    return false;
}

void cache::store(const chunk_key & key, const float * rows, size_t n_floats) {
    if (!rows || n_floats == 0 || !key.valid()) return;
    if (n_floats != size_t(key.n_tokens * key.n_embd)) return;
    const std::string key_hex = key.hex();
    std::vector<float> copy(rows, rows + n_floats);
    try {
        std::lock_guard<std::mutex> lock(mutex_);
        rebalance_memory_locked();
        write_entry_locked(key_hex, key, copy.data(), copy.size());
        memory_insert_locked(key_hex, std::move(copy));
    } catch (...) {
        ++errors_;
    }
}

bool cache::lookup_bytes(const chunk_key & key, std::vector<uint8_t> & bytes) {
    bytes.clear();
    if (!key.valid() || key.n_tokens == 0 || key.n_embd == 0) return false;
    const size_t n_floats = size_t(key.n_tokens) * size_t(key.n_embd);
    std::vector<float> rows;
    if (!lookup(key, rows)) return false;
    if (rows.size() != n_floats) {
        // A shape mismatch is a miss, never a partial read.
        return false;
    }
    bytes.resize(n_floats * sizeof(float));
    std::memcpy(bytes.data(), rows.data(), bytes.size());
    return true;
}

void cache::store_bytes(const chunk_key & key, const uint8_t * bytes, size_t n_bytes) {
    if (bytes == nullptr || n_bytes == 0 || n_bytes % sizeof(float) != 0) return;
    if (key.n_tokens == 0 || key.n_embd == 0) return;
    const size_t n_floats = n_bytes / sizeof(float);
    if (size_t(key.n_tokens) * size_t(key.n_embd) != n_floats) return;
    std::vector<float> rows(n_floats);
    std::memcpy(rows.data(), bytes, n_bytes);
    store(key, rows.data(), rows.size());
}

void cache::clear() {    std::lock_guard<std::mutex> lock(mutex_);
    memory_order_.clear();
    memory_.clear();
    memory_bytes_ = 0;
    memory_target_ = 0;
    ssd_bytes_ = 0;
    ssd_scanned_ = true;
    if (!enabled_) return;
    std::error_code ec;
    std::vector<fs::path> victims;
    fs::directory_iterator it(io_path(fs::u8path(cfg_.ssd_dir)), ec);
    if (ec) return;
    for (const auto & entry : it) {
        if (!entry.is_regular_file(ec)) continue;
        const auto name = entry.path().filename().u8string();
        const bool entry_file = name.size() == id_hex_bytes + 4 && name.compare(name.size() - 4, 4, ".bin") == 0;
        const bool temp_file = name.find(".bin.tmp-") != std::string::npos;
        if (entry_file || temp_file) victims.push_back(entry.path());
    }
    for (const auto & victim : victims) fs::remove(io_path(victim), ec);
}

size_t cache::clear_orphans(const std::set<std::string> & live_encoder_ids) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!enabled_) return 0;
    size_t removed = 0;
    std::error_code ec;
    struct victim {
        fs::path path;
        uint64_t bytes;
    };
    std::vector<victim> victims;
    {
        fs::directory_iterator it(io_path(fs::u8path(cfg_.ssd_dir)), ec);
        if (ec) return 0;
        size_t scanned = 0;
        for (const auto & entry : it) {
            if (scanned++ >= max_scan_entries) break;
            if (!entry.is_regular_file(ec)) continue;
            const auto name = entry.path().filename().u8string();
            if (name.size() != id_hex_bytes + 4 || name.compare(name.size() - 4, 4, ".bin") != 0) continue;
            std::ifstream in(io_path(entry.path()), std::ios::binary);
            std::array<unsigned char, entry_header_bytes> header{};
            in.read(reinterpret_cast<char *>(header.data()), std::streamsize(header.size()));
            const bool valid_header = in.gcount() == std::streamsize(header.size()) &&
                    get_u32(header.data()) == entry_magic;
            if (!valid_header) continue;
            const std::string encoder(reinterpret_cast<const char *>(header.data() + 8), id_hex_bytes);
            if (live_encoder_ids.count(encoder)) continue;
            const uint64_t bytes = entry.file_size(ec);
            if (ec) {
                ec.clear();
                continue;
            }
            victims.push_back({entry.path(), bytes});
        }
    }
    for (const auto & victim : victims) {
        if (!fs::remove(io_path(victim.path), ec)) {
            ec.clear();
            continue;
        }
        ++removed;
        ssd_bytes_ = ssd_bytes_ > victim.bytes ? ssd_bytes_ - victim.bytes : 0;
    }
    return removed;
}

status cache::snapshot() const {
    std::lock_guard<std::mutex> lock(mutex_);
    status out;
    out.dir = cfg_.ssd_dir;
    out.ssd_limit_bytes = cfg_.ssd_limit_bytes;
    out.ssd_bytes = ssd_bytes_;
    out.ssd_entries = 0;
    out.memory_limit_bytes = cfg_.memory_limit_bytes;
    out.memory_target_bytes = memory_target_;
    out.memory_bytes = memory_bytes_;
    out.memory_entries = memory_.size();
    out.hits = hits_;
    out.misses = misses_;
    out.memory_hits = memory_hits_;
    out.stores = stores_;
    out.evictions = evictions_;
    out.errors = errors_;
    out.stored_payload_bytes = stored_payload_bytes_;
    out.stored_disk_bytes = stored_disk_bytes_;
    if (enabled_) {
        std::error_code ec;
        fs::directory_iterator it(io_path(fs::u8path(cfg_.ssd_dir)), ec);
        if (!ec) {
            for (const auto & entry : it) {
                if (!entry.is_regular_file(ec)) continue;
                const auto name = entry.path().filename().u8string();
                if (name.size() == id_hex_bytes + 4 && name.compare(name.size() - 4, 4, ".bin") == 0) ++out.ssd_entries;
            }
        }
    }
    return out;
}

std::string cache_png(cache & media, const std::vector<uint8_t> & png, std::vector<uint8_t> * png_out) {
    if (!media.enabled() || png.empty()) {
        return "off";
    }

    // Frame [uint64 byte count][PNG][zero padding] so any PNG length fits the
    // float-row storage (the same framing the vision path uses).
    std::vector<uint8_t> payload(8 + png.size(), 0);
    const uint64_t png_bytes = png.size();
    std::memcpy(payload.data(), &png_bytes, sizeof(png_bytes));
    std::memcpy(payload.data() + 8, png.data(), png.size());
    while (payload.size() % sizeof(float) != 0) {
        payload.push_back(0);
    }

    chunk_key key;
    key.encoder_id = digest_hex("png-screenshot-v2", 17);
    key.content_id = digest_hex(png.data(), png.size());
    key.chunk_type = 0;
    key.ordinal    = 0;
    key.n_tokens   = payload.size() / sizeof(float);
    key.n_embd     = 1;

    std::vector<uint8_t> cached;
    if (media.lookup_bytes(key, cached) && cached.size() == payload.size()) {
        uint64_t stored = 0;
        std::memcpy(&stored, cached.data(), sizeof(stored));
        if (stored == png.size() && 8 + stored <= cached.size()) {
            std::vector<uint8_t> candidate(cached.begin() + 8, cached.begin() + 8 + ptrdiff_t(stored));
            // verify the content hash: a collision or corrupted file is a miss
            if (digest_hex(candidate.data(), candidate.size()) == key.content_id) {
                if (png_out) *png_out = std::move(candidate);
                return "hit";
            }
        }
    }

    media.store_bytes(key, payload.data(), payload.size());
    return "miss";
}

} // namespace server_media_cache
