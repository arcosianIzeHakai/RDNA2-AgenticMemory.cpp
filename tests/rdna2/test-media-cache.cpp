#include "server-media-cache.h"

#include <atomic>
#include <chrono>
#include <thread>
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

    // 9.3 - strong identity: a same-size mid-file rewrite with the original
    // timestamp restored is still detected (head/tail sampling missed this).
    {
        const fs::path strong = root / "encoder-strong.gguf";
        write_bytes(strong, std::string(4096, 'a'));
        const auto stamp = fs::last_write_time(strong);
        const std::string before = encoder_identity(strong.u8string());
        flip_byte(strong, 2048);
        fs::last_write_time(strong, stamp);
        CHECK(fs::file_size(strong) == 4096);
        CHECK(encoder_identity(strong.u8string()) != before);
    }

    // Key derivation is deterministic and field-sensitive.
    CHECK(make_key().hex() == make_key().hex());
    CHECK(make_key().hex() != make_key(1).hex());
    CHECK(make_key().hex() != make_key(0, 'c').hex());
    {
        chunk_key bad = make_key();
        bad.content_id = "not-a-hash";
        CHECK(!bad.valid());
        // 9.3 - geometry is part of the representation identity.
        chunk_key shaped = make_key();
        shaped.geometry = "t1:npos=4:grid=2x2";
        chunk_key reshaped = shaped;
        reshaped.geometry = "t1:npos=4:grid=4x1";
        CHECK(shaped.hex() != reshaped.hex());
        CHECK(shaped.hex() != make_key().hex());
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

    // 9.3 - single-flight: concurrent identical encodes run the work once;
    // a shared failure publishes nothing and the next attempt can succeed.
    {
        cache c(cfg);
        const auto key = make_key(0, 'f', '9');
        std::atomic<int> runs{0};
        const std::function<bool()> work = [&]() {
            ++runs;
            std::this_thread::sleep_for(std::chrono::milliseconds(60));
            const auto rows = make_rows(key.n_tokens * key.n_embd, 1.0f);
            c.store(key, rows.data(), rows.size());
            return true;
        };
        cache::flight_outcome outcomes[4];
        std::vector<std::thread> threads;
        for (int i = 0; i < 4; ++i) {
            threads.emplace_back([&, i]() { outcomes[i] = c.run_single_flight(key, work); });
        }
        for (auto & thread : threads) thread.join();
        CHECK(runs.load() == 1);
        int leaders = 0, followers_ok = 0;
        for (const auto outcome : outcomes) {
            if (outcome == cache::flight_outcome::leader_ran_ok) ++leaders;
            if (outcome == cache::flight_outcome::follower_shared_ok) ++followers_ok;
        }
        CHECK(leaders == 1 && followers_ok == 3);
        std::vector<float> loaded;
        CHECK(c.lookup(key, loaded) && loaded.size() == key.n_tokens * key.n_embd);

        const auto fail_key = make_key(0, 'f', '8');
        std::atomic<int> fail_runs{0};
        const auto fail_outcome = c.run_single_flight(fail_key, [&]() {
            ++fail_runs;
            return false;
        });
        CHECK(fail_outcome == cache::flight_outcome::leader_ran_failed && fail_runs.load() == 1);
        CHECK(!c.lookup(fail_key, loaded)); // failure published no valid entry
        const auto retry_outcome = c.run_single_flight(fail_key, [&]() {
            ++fail_runs;
            const auto rows = make_rows(fail_key.n_tokens * fail_key.n_embd, 2.0f);
            c.store(fail_key, rows.data(), rows.size());
            return true;
        });
        CHECK(retry_outcome == cache::flight_outcome::leader_ran_ok && fail_runs.load() == 2);
        CHECK(c.lookup(fail_key, loaded)); // the key was not wedged by the failure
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
