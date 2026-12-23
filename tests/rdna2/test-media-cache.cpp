#include "server-media-cache.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace server_media_cache;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static chunk_key make_key(uint32_t ordinal = 0, char encoder = 'a', char content = 'b') {
    chunk_key key;
    key.encoder_id = std::string(64, encoder);
    key.content_id = std::string(64, content);
    key.chunk_type = 1;
    key.ordinal = ordinal;
    key.n_tokens = 4;
    key.n_embd = 8;
    return key;
}

static std::vector<float> make_rows(uint64_t count, float base) {
    std::vector<float> rows(static_cast<size_t>(count));
    for (size_t i = 0; i < rows.size(); ++i) rows[i] = base + float(i) * 0.5f;
    return rows;
}

static void write_bytes(const fs::path & path, const std::string & bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), std::streamsize(bytes.size()));
}

static std::string read_bytes(const fs::path & path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

static void flip_byte(const fs::path & path, size_t offset) {
    auto bytes = read_bytes(path);
    CHECK(offset < bytes.size());
    bytes[offset] = char(bytes[offset] ^ 0x40);
    write_bytes(path, bytes);
}

static int run() {
    const fs::path root = fs::temp_directory_path() / "media-cache-unit-test";
    fs::remove_all(root);
    fs::create_directories(root / "media");
    fs::create_directories(root / "data");
    // A sibling snapshot-like file proves the lifecycles do not overlap.
    write_bytes(root / "data" / "snapshot.bin", "snapshot-authoritative");

    uint64_t ram_available = 8ull * 1024 * 1024 * 1024;
    uint64_t process_resident = 2ull * 1024 * 1024 * 1024;
    uint64_t disk_available = 500ull * 1024 * 1024 * 1024;

    config cfg;
    cfg.ssd_dir = (root / "media").u8string();
    cfg.ssd_limit_bytes = 64ull * 1024;
    cfg.memory_limit_bytes = 4096;
    cfg.disk_reserve_bytes = 100ull * 1024 * 1024 * 1024;
    cfg.ram_floor_bytes = 512ull * 1024 * 1024;
    cfg.process_limit_bytes = 14ull * 1024 * 1024 * 1024;
    cfg.available_ram = [&ram_available]() { return ram_available; };
    cfg.process_ram = [&process_resident]() { return process_resident; };
    cfg.available_disk = [&disk_available]() { return disk_available; };

    // Encoder identity: stable for one file, changes when the file changes.
    const fs::path encoder = root / "encoder.gguf";
    write_bytes(encoder, std::string(1024, 'x'));
    const std::string identity_a = encoder_identity(encoder.u8string());
    CHECK(identity_a.size() == 64);
    CHECK(identity_a == encoder_identity(encoder.u8string()));
    write_bytes(encoder, std::string(1024, 'y'));
    fs::last_write_time(encoder, fs::file_time_type::clock::now() + std::chrono::seconds(2));
    const std::string identity_b = encoder_identity(encoder.u8string());
    CHECK(identity_a != identity_b);
    CHECK(encoder_identity("") == std::string());

    // Key derivation is deterministic and field-sensitive.
    CHECK(make_key().hex() == make_key().hex());
    CHECK(make_key().hex() != make_key(1).hex());
    CHECK(make_key().hex() != make_key(0, 'c').hex());
    {
        chunk_key bad = make_key();
        bad.content_id = "not-a-hash";
        CHECK(!bad.valid());
        bad = make_key();
        bad.n_tokens = 0;
        CHECK(!bad.valid());
    }

    {
        cache c(cfg);
        CHECK(c.enabled());
        CHECK(fs::exists(root / "media" / schema_marker_name));

        const auto key = make_key();
        const auto rows = make_rows(key.n_tokens * key.n_embd, 3.0f);
        std::vector<float> loaded;

        // Miss, store, memory hit, then SSD-only hit through a fresh instance.
        CHECK(!c.lookup(key, loaded));
        c.store(key, rows.data(), rows.size());
        CHECK(c.lookup(key, loaded));
        CHECK(loaded == rows);
        CHECK(c.lookup(key, loaded)); // memory tier
        auto st = c.snapshot();
        CHECK(st.memory_hits == 2); // both hits after the store came from RAM
        CHECK(st.ssd_entries == 1);

        {
            cache fresh(cfg);
            CHECK(fresh.lookup(key, loaded));
            CHECK(loaded == rows);
        }

        // A corrupted payload is a detected miss, never a wrong embedding.
        // Corrupt the stored payload digest: the payload itself is what is
        // authenticated, so trailing deflate padding-bit flips are tolerated
        // by design.
        const fs::path entry = root / "media" / (key.hex() + ".bin");
        CHECK(fs::exists(entry));
        flip_byte(entry, 190); // inside the 32-byte payload SHA-256 at offset 184
        {
            cache fresh(cfg);
            CHECK(!fresh.lookup(key, loaded));
        }

        // Truncated entry: miss.
        c.store(key, rows.data(), rows.size()); // rewrite a valid entry
        {
            auto bytes = read_bytes(entry);
            bytes.resize(bytes.size() / 2);
            write_bytes(entry, bytes);
            cache fresh(cfg);
            CHECK(!fresh.lookup(key, loaded));
        }

        // A different key (ordinal) never reads another chunk's rows.
        c.store(key, rows.data(), rows.size());
        {
            cache fresh(cfg);
            CHECK(!fresh.lookup(make_key(1), loaded));
        }

        // Sibling snapshot files are outside the media lifecycle.
        c.clear();
        CHECK(fs::exists(root / "data" / "snapshot.bin"));
        CHECK(read_bytes(root / "data" / "snapshot.bin") == "snapshot-authoritative");
        {
            cache fresh(cfg);
            CHECK(!fresh.lookup(key, loaded));
        }

        // Orphan clearing only removes encoders that are no longer installed.
        const auto keep = make_key(0, 'a');
        const auto orphan = make_key(0, 'c');
        const auto keep_rows = make_rows(keep.n_tokens * keep.n_embd, 1.0f);
        const auto orphan_rows = make_rows(orphan.n_tokens * orphan.n_embd, 2.0f);
        c.store(keep, keep_rows.data(), keep_rows.size());
        c.store(orphan, orphan_rows.data(), orphan_rows.size());
        const size_t removed_orphans = c.clear_orphans({keep.encoder_id});
        if (removed_orphans != 1) {
            std::cerr << "clear_orphans removed=" << removed_orphans << " files:";
            for (const auto & e : fs::directory_iterator(root / "media")) std::cerr << " " << e.path().filename().u8string();
            std::cerr << "\n";
        }
        CHECK(removed_orphans == 1);
        {
            cache fresh(cfg);
            CHECK(fresh.lookup(keep, loaded));
            CHECK(loaded == keep_rows);
            CHECK(!fresh.lookup(orphan, loaded));
        }

        // The free-space floor refuses media writes instead of eating it.
        disk_available = 50ull * 1024 * 1024 * 1024; // below the 100 GB reserve
        const auto refused = make_key(0, 'd', 'd');
        const auto refused_rows = make_rows(refused.n_tokens * refused.n_embd, 4.0f);
        c.store(refused, refused_rows.data(), refused_rows.size());
        {
            cache fresh(cfg);
            CHECK(!fresh.lookup(refused, loaded));
        }
        disk_available = 500ull * 1024 * 1024 * 1024;

        // Memory pressure shaves the RAM tier to zero; SSD still serves it.
        ram_available = 128ull * 1024 * 1024; // below the runtime floor
        c.rebalance_memory();
        st = c.snapshot();
        CHECK(st.memory_bytes == 0);
        CHECK(st.memory_entries == 0);
        CHECK(c.lookup(keep, loaded));
        CHECK(loaded == keep_rows);
        ram_available = 8ull * 1024 * 1024 * 1024;
    }

    // SSD budget eviction: a dedicated budget smaller than two entries keeps
    // only the newest.
    {
        const auto first = make_key(0, 'e', '1');
        const auto second = make_key(0, 'e', '2');
        const auto rows = make_rows(first.n_tokens * first.n_embd, 5.0f);
        uint64_t one_entry = 0;
        {
            cache c(cfg);
            c.store(first, rows.data(), rows.size());
            one_entry = fs::file_size(root / "media" / (first.hex() + ".bin"));
            fs::last_write_time(root / "media" / (first.hex() + ".bin"),
                    fs::file_time_type::clock::now() - std::chrono::hours(1));
        }
        config small = cfg;
        small.ssd_limit_bytes = one_entry + one_entry / 2; // one fits, two do not
        cache c(small);
        c.store(second, rows.data(), rows.size());
        std::vector<float> loaded;
        CHECK(c.lookup(second, loaded));
        cache fresh(small);
        CHECK(!fresh.lookup(first, loaded));
        const auto st = fresh.snapshot();
        CHECK(st.ssd_bytes <= small.ssd_limit_bytes);
        CHECK(c.snapshot().evictions >= 1); // eviction happened in the writer instance
    }

    fs::remove_all(root);
    std::cout << "PASS media_cache checks=" << checks << " no_GPU=true\n";
    return 0;
}

int main() {
    try {
        return run();
    } catch (const std::exception & e) {
        std::cerr << "FAIL media_cache checks=" << checks << ": " << e.what() << "\n";
        return 1;
    }
}
