// 1183 PIA episodic-anchor ingestion: transcript -> anchored, deduplicated,
// ordered episodes with similarity retrieval. No model, no GPU, no I/O.
#include "server-episodic-anchors.h"

#include "nlohmann/json.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace server_episodic;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static const episode * by_key(const episode_store & store, const std::string & key) {
    for (const auto & entry : store.episodes()) if (entry.key == key) return &entry;
    return nullptr;
}

int main() {
    try {
        const std::vector<turn> transcript = {
            { "user", "Please remember the Blue Harbor address: 12 Dock Street." },
            { "assistant", "Noted - Blue Harbor, 12 Dock Street." },
            { "user", "The lighthouse keeper said the tide table is in the shed." },
            { "assistant", "I will quote \"lighthouse keeper\" for the record." },
            { "user", "Cape Ada is where the shed is." },
        };
        config cfg;
        cfg.window_before = 1;
        cfg.window_after = 1;
        episode_store store;
        std::string error;
        CHECK(store.ingest(transcript, cfg, &error));

        // ---- distinct anchors produce separate episodes ----
        CHECK(store.episodes().size() == 8);
        CHECK(by_key(store, "blue") != nullptr && by_key(store, "harbor") != nullptr);
        CHECK(by_key(store, "12") != nullptr && by_key(store, "cape") != nullptr);
        CHECK(by_key(store, "ada") != nullptr && by_key(store, "lighthouse keeper") != nullptr);

        // ---- repeated anchors merge instead of duplicating ----
        size_t blue_count = 0;
        for (const auto & entry : store.episodes()) if (entry.key == "blue") ++blue_count;
        CHECK(blue_count == 1);
        const episode * blue = by_key(store, "blue");
        CHECK(blue->occurrences == 2 && blue->quoted == 0);
        CHECK(blue->score == 2.0);
        CHECK(blue->first_turn == 0 && blue->last_turn == 1);
        const episode * keeper = by_key(store, "lighthouse keeper");
        CHECK(keeper->occurrences == 1 && keeper->quoted == 1);
        CHECK(keeper->score == 1.5);

        // ---- window boundaries ----
        CHECK(blue->turns == std::vector<size_t>({ 0, 1, 2 })); // start clamped at 0
        CHECK(keeper->turns == std::vector<size_t>({ 2, 3, 4 }));
        CHECK(by_key(store, "cape")->turns == std::vector<size_t>({ 3, 4 })); // end clamped
        CHECK(by_key(store, "12")->turns == std::vector<size_t>({ 0, 1, 2 }));
        bool windows_ordered = true;
        for (const auto & entry : store.episodes()) {
            windows_ordered = windows_ordered && !entry.turns.empty() &&
                    std::is_sorted(entry.turns.begin(), entry.turns.end()) && !entry.text.empty();
        }
        CHECK(windows_ordered);

        // ---- the episode list is ordered and ids are stable ----
        bool ordered = true;
        for (size_t i = 0; i < store.episodes().size(); ++i) {
            ordered = ordered && store.episodes()[i].id == i;
            if (i > 0) ordered = ordered && store.episodes()[i - 1].first_turn <= store.episodes()[i].first_turn;
        }
        CHECK(ordered);

        // ---- retrieval by similarity ----
        const std::vector<size_t> keeper_hits = store.retrieve("lighthouse keeper", 3);
        CHECK(!keeper_hits.empty() && keeper_hits[0] == keeper->id);
        const std::vector<size_t> cape_hits = store.retrieve("Cape Ada", 3);
        CHECK(!cape_hits.empty());
        CHECK(cape_hits[0] == by_key(store, "cape")->id || cape_hits[0] == by_key(store, "ada")->id);
        CHECK(store.retrieve("lighthouse keeper", 0).empty());
        CHECK(store.retrieve("", 3).empty());
        CHECK(store.retrieve("lighthouse keeper", 3, 1.0).empty()); // nothing is a perfect cosine

        // ---- determinism ----
        episode_store again;
        CHECK(again.ingest(transcript, cfg, &error));
        CHECK(again.episodes().size() == store.episodes().size());
        bool same = again.episodes().size() == store.episodes().size();
        for (size_t i = 0; same && i < store.episodes().size(); ++i) {
            same = again.episodes()[i].key == store.episodes()[i].key &&
                    again.episodes()[i].occurrences == store.episodes()[i].occurrences &&
                    again.episodes()[i].turns == store.episodes()[i].turns;
        }
        CHECK(same);
        CHECK(again.retrieve("lighthouse keeper", 3) == keeper_hits);

        // ---- edge cases ----
        episode_store empty_store;
        CHECK(empty_store.ingest({}, cfg, &error));
        CHECK(empty_store.episodes().empty());
        CHECK(empty_store.retrieve("anything", 5).empty());
        // A single turn that is one anchor: the window is just that turn.
        episode_store single;
        CHECK(single.ingest({ { "user", "Alpha" } }, cfg, &error));
        CHECK(single.episodes().size() == 1);
        CHECK(single.episodes()[0].turns == std::vector<size_t>({ 0 }));

        // ---- malformed input is refused ----
        episode_store refused;
        CHECK(!refused.ingest({ { "", "hello" } }, cfg, &error));
        CHECK(!error.empty());
        CHECK(!refused.ingest({ { "user", "" } }, cfg, &error));
        config zero;
        zero.max_episodes = 0;
        CHECK(!refused.ingest(transcript, zero, &error));
        config tight;
        tight.max_episodes = 1;
        CHECK(!refused.ingest(transcript, tight, &error)); // the store is full, not truncated
        CHECK(refused.episodes().empty());

        // ---- persistence into the identity store (CPU-24) ----
        {
            const std::string payload = serialize_episodes(store.episodes());
            std::vector<episode> loaded;
            CHECK(parse_episodes(payload, loaded, &error));
            CHECK(loaded.size() == store.episodes().size());
            bool identical = loaded.size() == store.episodes().size();
            for (size_t i = 0; identical && i < loaded.size(); ++i) {
                const episode & a = loaded[i];
                const episode & b = store.episodes()[i];
                identical = a.id == b.id && a.key == b.key && a.anchor == b.anchor &&
                        a.first_turn == b.first_turn && a.last_turn == b.last_turn &&
                        a.occurrences == b.occurrences && a.quoted == b.quoted &&
                        a.score == b.score && a.turns == b.turns && a.text == b.text;
            }
            CHECK(identical);
            // Through the identity store's episodic layer.
            server_identity::profile_store identity;
            CHECK(identity.set("identity", "name", "rdna2-test", &error));
            CHECK(identity.set("identity", "schema_version", "1", &error));
            CHECK(identity.check().ok);
            CHECK(save_to_identity(identity, store.episodes(), &error));
            CHECK(identity.get("episodic", "anchors") == payload);
            std::vector<episode> from_identity;
            CHECK(load_from_identity(identity, from_identity, &error));
            CHECK(from_identity.size() == loaded.size());
            // Retrieval still works after the round-trip.
            episode_store restored;
            CHECK(restored.restore(from_identity, &error));
            CHECK(restored.retrieve("lighthouse keeper", 3) == keeper_hits);
            // An empty list round-trips too.
            std::vector<episode> empty_loaded;
            CHECK(parse_episodes(serialize_episodes({}), empty_loaded, &error));
            CHECK(empty_loaded.empty());
            // Corrupt, partial and tampered payloads are refused.
            std::string corrupt = payload;
            corrupt[10] = '#';
            CHECK(!parse_episodes(corrupt, loaded, &error));
            CHECK(!error.empty());
            auto doc = nlohmann::json::parse(payload);
            doc["episodes"].erase(doc["episodes"].begin()); // stale count = partially written
            CHECK(!parse_episodes(doc.dump(), loaded, &error));
            CHECK(!parse_episodes(payload.substr(0, payload.size() / 2), loaded, &error)); // truncated
            doc = nlohmann::json::parse(payload);
            doc["schema"] = "episodic_anchors_v2";
            CHECK(!parse_episodes(doc.dump(), loaded, &error));
            doc = nlohmann::json::parse(payload);
            doc["episodes"][1]["id"] = 99;
            CHECK(!parse_episodes(doc.dump(), loaded, &error));
            doc = nlohmann::json::parse(payload);
            doc["episodes"][0]["key"] = doc["episodes"][1]["key"]; // duplicate key
            CHECK(!parse_episodes(doc.dump(), loaded, &error));
            // Loading from an identity store without the payload is refused.
            server_identity::profile_store empty_identity;
            std::vector<episode> nothing;
            CHECK(!load_from_identity(empty_identity, nothing, &error));
            // A restored list must satisfy the same coherence checks.
            std::vector<episode> tampered = from_identity;
            tampered[0].id = 42;
            CHECK(!restored.restore(tampered, &error));
        }

        // ---- session-to-session continuity (CPU-64) ----
        // The identity store's episodic layer is the durable payload; a
        // restart reads it back and a related query retrieves the right
        // episode. Persistence runs as one directed DMA pulse per observation.
        {
            namespace fs = std::filesystem;
            const auto root = fs::temp_directory_path() / ("episodic-session-" +
                    std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
            fs::remove_all(root);
            const auto path = (root / "scope" / "identity.json").u8string();
            const std::vector<turn> session = {
                { "user", "Ship the crate to Blue Harbor, dock 12." },
                { "assistant", "Crate scheduled for Blue Harbor, dock 12." },
                { "user", "The receiver is Captain Vega." },
            };
            session_config cfg;
            cfg.enabled = true;

            // Disabled: observe and retrieve are no-ops and nothing is written.
            session_config off;
            session_store inert;
            CHECK(inert.open(path, off, &error));
            CHECK(!inert.enabled());
            CHECK(inert.observe(session, &error));
            CHECK(inert.retrieve("Blue Harbor", 3).empty());
            CHECK(!fs::exists(path));

            // A session writes anchors through the identity store.
            session_store first;
            CHECK(first.open(path, cfg, &error));
            CHECK(first.observe(session, &error));
            CHECK(fs::exists(path));
            CHECK(first.persistence_pulses() == 1);
            CHECK(first.identity().get("episodic", "anchors") == serialize_episodes(first.episodes()));

            // A restart reads them back and retrieves the right episode.
            session_store restarted;
            CHECK(restarted.open(path, cfg, &error));
            CHECK(!restarted.episodes().empty());
            CHECK(restarted.episodes().size() == first.episodes().size());
            const auto hits = restarted.retrieve("Blue Harbor dock", 3);
            CHECK(!hits.empty() && hits[0].key == "blue");
            const auto vega = restarted.retrieve("Vega", 2);
            CHECK(std::any_of(vega.begin(), vega.end(), [](const episode & e) { return e.key == "vega"; }));

            // A corrupt durable store is refused, never silently emptied.
            {
                std::ofstream out(path, std::ios::binary | std::ios::trunc);
                out << "{\"schema\":\"not-an-identity-profile\"}";
            }
            session_store corrupt;
            CHECK(!corrupt.open(path, cfg, &error));
            CHECK(!error.empty());
            fs::remove_all(root);
        }

        std::printf("PASS episodic_anchors checks=%u no_GPU=true\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL episodic_anchors checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
