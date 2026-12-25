// 1160 - the bounded runtime log ring behind /v1/runtime?op=logs.
#include "server-log-service.h"
#include "nlohmann/json.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>

using namespace server_log_service;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) { \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); \
    throw std::runtime_error("check failed"); } } while (0)

int main() {
    try {
        // entry cap: the oldest entries are dropped and counted
        {
            ring_buffer ring(4, 1024 * 1024);
            for (int i = 0; i < 10; ++i) ring.add(level::info, "server", "message " + std::to_string(i));
            CHECK(ring.size() == 4);
            CHECK(ring.dropped() == 6);
            filter f;
            f.min_level = level::trace;
            const auto all = ring.query(f);
            CHECK(all.entries.size() == 4);
            CHECK(all.entries.front().text == "message 6");
            CHECK(all.entries.back().text == "message 9");
            CHECK(all.dropped == 6);
        }
        // byte cap: bounded by bytes as well as entries
        {
            ring_buffer ring(1000, 512);
            const std::string big(200, 'x');
            for (int i = 0; i < 20; ++i) ring.add(level::info, "server", big);
            CHECK(ring.size() < 20);
            CHECK(ring.bytes() <= 512);
            CHECK(ring.dropped() > 0);
        }
        // text is truncated per entry
        {
            ring_buffer ring(10, 1024 * 1024);
            ring.add(level::info, "server", std::string(ring_buffer::max_text_chars + 100, 'y'));
            filter f;
            const auto result = ring.query(f);
            CHECK(result.entries.size() == 1);
            CHECK(result.entries[0].text.size() == ring_buffer::max_text_chars);
        }
        // filtering by feature, level, after-seq and limit
        {
            ring_buffer ring(100, 1024 * 1024);
            ring.add(level::debug, "ssd", "ssd debug");
            ring.add(level::info,  "ssd", "ssd info");
            ring.add(level::warn,  "kv",  "kv warn");
            ring.add(level::error, "kv",  "kv error");
            filter f;
            f.features = {"ssd"};
            f.min_level = level::debug;
            auto result = ring.query(f);
            CHECK(result.entries.size() == 2);
            CHECK(result.entries[0].feature == "ssd");
            f.min_level = level::info;
            result = ring.query(f);
            CHECK(result.entries.size() == 1);
            CHECK(result.entries[0].text == "ssd info");
            f = filter{};
            f.after_seq = result.next_seq;
            result = ring.query(f);
            CHECK(result.entries.size() == 2);
            CHECK(result.entries[0].feature == "kv");
            f.limit = 1;
            result = ring.query(f);
            CHECK(result.entries.size() == 1);
            CHECK(result.next_seq == result.entries[0].seq);
        }
        // clear resets content, bytes and the dropped counter but not the seq
        {
            ring_buffer ring(10, 1024 * 1024);
            ring.add(level::info, "server", "a");
            ring.add(level::info, "server", "b");
            const uint64_t seq = ring.last_seq();
            CHECK(seq == 2);
            ring.clear();
            CHECK(ring.size() == 0);
            CHECK(ring.bytes() == 0);
            CHECK(ring.dropped() == 0);
            ring.add(level::info, "server", "c");
            CHECK(ring.last_seq() == 3);
        }
        // feature names and levels
        CHECK(known_feature("ssd") && known_feature("kv") && known_feature("computer-use") && known_feature("media"));
        CHECK(!known_feature("nope"));
        level parsed = level::info;
        CHECK(parse_level("warn", parsed) && parsed == level::warn);
        CHECK(!parse_level("verbose", parsed));
        // default inference from the existing macro families
        CHECK(infer_feature("srv    load_model: loading model") == "server");
        CHECK(infer_feature("slot   operator(): id 0") == "server");
        // A model-library KV line is tagged kv so ?feature=kv can select it.
        CHECK(infer_feature("llama_kv_cache: KV self size") == "kv");
        CHECK(infer_feature("ggml_cuda: some HIP line") == "hip");
        CHECK(infer_feature("rdna2-media-worker: step 1/4") == "media");
        CHECK(infer_feature("rdna2-audio-worker: generated wav") == "media");
        // "hip" is a token, not a substring of ordinary words.
        CHECK(infer_feature("relationship ownership shipped") != "hip");
        CHECK(infer_feature("hip: kernel") == "hip");
        CHECK(infer_feature("[hip] kernel") == "hip");

        // Non-UTF-8 log text is sanitized at ingestion, so json dump() never
        // throws on it (the logs op used to 500 once one such entry existed).
        {
            ring_buffer ring(10, 1024 * 1024);
            std::string bad = "before ";
            bad += '\xFF';
            bad += " mid ";
            bad += '\xE2'; // truncated 3-byte sequence
            bad += " after";
            ring.add(level::error, "server", bad);
            filter f;
            const auto result = ring.query(f);
            CHECK(result.entries.size() == 1);
            const std::string & text = result.entries[0].text;
            CHECK(text.find('\xFF') == std::string::npos);
            CHECK(text.rfind("before ", 0) == 0);
            CHECK(text.find("after") != std::string::npos);
            bool threw = false;
            try { (void) nlohmann::json{{"text", text}}.dump(); } catch (...) { threw = true; }
            CHECK(!threw);
        }
        // The text cap is applied on a UTF-8 boundary, never inside a sequence.
        {
            ring_buffer ring(10, 1024 * 1024);
            std::string text;
            for (int i = 0; i < (int) ring_buffer::max_text_chars; ++i) text += "\xE2\x82\xAC"; // EUR sign, 3 bytes
            ring.add(level::info, "server", text);
            filter f;
            const auto result = ring.query(f);
            CHECK(result.entries.size() == 1);
            const auto & stored = result.entries[0].text;
            CHECK(stored.size() <= ring_buffer::max_text_chars);
            CHECK(stored.size() % 3 == 0);
            bool threw = false;
            try { (void) nlohmann::json{{"text", stored}}.dump(); } catch (...) { threw = true; }
            CHECK(!threw);
        }

        std::printf("[PASS] log service checks=%u\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "[FAIL] %s\n", e.what());
        return 1;
    }
}
