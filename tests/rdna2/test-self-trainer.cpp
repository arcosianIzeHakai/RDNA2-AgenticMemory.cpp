// 1215 idle self-training trainer core: pair collection, deterministic
// training, exact weight serialization and the load/validate path. No model,
// no GPU.
#include "server-self-trainer.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace server_self_trainer;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static bool same_bits(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

static config small_config() {
    config cfg;
    cfg.features = 2;
    cfg.epochs = 120;
    cfg.learning_rate = 0.05f;
    return cfg;
}

// Linearly separable: target 1 exactly when the second feature is positive.
static std::vector<training_pair> separable() {
    std::vector<training_pair> pairs;
    for (int i = 0; i < 32; ++i) {
        const float x = float(i % 8) / 8.0f - 0.5f;
        training_pair p;
        p.features = {1.0f, x};
        p.target = x > 0.0f ? 1.0f : 0.0f;
        p.key = std::to_string(i);
        pairs.push_back(std::move(p));
    }
    return pairs;
}

int main() {
    try {
        // Collected pairs are filtered and deduplicated.
        {
            const std::vector<signal> signals{
                {"tool_call", true, 0.25, 0.5},
                {"tool_call", true, 0.25, 0.5},   // duplicate key, same outcome
                {"tool_call", false, 0.25, 0.5},  // duplicate key, latest outcome wins
                {"acceptance", true, 0.75, 1.0},
                {"bogus", true, 0.1, 0.1},        // unknown kind
                {"eviction", true, -1.0, 0.0},    // negative value
                {"eviction", true, 0.0, std::nan("")}, // non-finite
            };
            const auto collected = collect_pairs(signals);
            CHECK(collected.filtered == 3);
            CHECK(collected.duplicates == 2);
            CHECK(collected.pairs.size() == 2);
            CHECK(collected.pairs[0].target == 0.0f); // the later tool_call outcome
            CHECK(collected.pairs[1].source == "acceptance");
            CHECK(collected.pairs[1].target == 1.0f);
            CHECK(collected.pairs[1].features[1] == 1.0f);
            CHECK(collected.pairs[0].features[3] == 0.25f);
            // The pair cap filters instead of growing.
            config capped;
            capped.max_pairs = 1;
            CHECK(collect_pairs(signals, capped).pairs.size() == 1);
        }
        // Training reduces the loss deterministically.
        {
            std::vector<double> loss_curve;
            const auto trained = train(separable(), small_config(), &loss_curve);
            CHECK(trained.examples == 32);
            CHECK(loss_curve.size() == small_config().epochs);
            CHECK(loss_curve.front() > loss_curve.back());
            CHECK(loss_curve.back() < loss_curve.front() * 0.5);
            for (const double value : loss_curve) CHECK(std::isfinite(value));
            const auto again = train(separable(), small_config());
            CHECK(same_bits(trained.w2, again.w2));
            CHECK(trained.b2 == again.b2);
            CHECK(trained.seed == again.seed);
        }
        // A hidden layer trains too.
        {
            config cfg = small_config();
            cfg.hidden = 4;
            std::vector<double> loss_curve;
            const auto trained = train(separable(), cfg, &loss_curve);
            CHECK(trained.w1.size() == 4 * 2 && trained.w2.size() == 4);
            CHECK(loss_curve.back() < loss_curve.front());
        }
        // Weights serialize and deserialize exactly.
        {
            const auto trained = train(separable(), small_config());
            const std::string raw = serialize(trained);
            weights loaded;
            std::string error;
            CHECK(deserialize(raw, loaded, error));
            CHECK(error.empty());
            CHECK(loaded.features == trained.features && loaded.hidden == trained.hidden);
            CHECK(loaded.examples == trained.examples && loaded.seed == trained.seed);
            CHECK(same_bits(loaded.w2, trained.w2));
            CHECK(loaded.b2 == trained.b2);
            // The file path round-trips too.
            const auto dir = std::filesystem::temp_directory_path() / "self-trainer-test";
            std::filesystem::create_directories(dir);
            const std::string path = (dir / "weights.json").string();
            CHECK(save(path, trained, error));
            weights from_file;
            CHECK(load(path, from_file, error));
            CHECK(same_bits(from_file.w2, trained.w2));
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
        // Corrupt serialization is refused.
        {
            weights loaded;
            std::string error;
            CHECK(!deserialize("not json", loaded, error));
            CHECK(!error.empty());
            auto document = nlohmann::json::parse(serialize(train(separable(), small_config())));
            document["schema"] = "self_trainer_weights_v0";
            CHECK(!deserialize(document.dump(), loaded, error));
            document = nlohmann::json::parse(serialize(train(separable(), small_config())));
            document["w2"].erase(document["w2"].begin());
            CHECK(!deserialize(document.dump(), loaded, error));
            document = nlohmann::json::parse(serialize(train(separable(), small_config())));
            document["w2"][0] = 1e300; // overflows a float
            CHECK(!deserialize(document.dump(), loaded, error));
            CHECK(!error.empty());
            weights missing;
            CHECK(!load("Z:/no/such/weights.json", missing, error));
        }
        // Edge cases: no data and one pair.
        {
            std::vector<double> loss_curve;
            const auto empty = train({}, small_config(), &loss_curve);
            CHECK(empty.examples == 0);
            CHECK(loss_curve.empty());
            CHECK(loss(empty, {}) == 0.0);
            const auto source = separable();
            const std::vector<training_pair> one_pair(source.begin(), source.begin() + 1);
            const auto one = train(one_pair, small_config());
            CHECK(one.examples == 1);
            CHECK(std::isfinite(loss(one, one_pair)));
        }
        // The trainer handoff: a verified JSONL dataset becomes versioned
        // weights written atomically, with a report; a bad dataset leaves no
        // adapter behind.
        {
            const auto dir = std::filesystem::temp_directory_path() / "self-trainer-handoff";
            std::filesystem::create_directories(dir);
            const std::string dataset = (dir / "dataset.jsonl").string();
            {
                std::ofstream out(dataset, std::ios::binary | std::ios::trunc);
                out << nlohmann::json({{"verified", true}, {"conversations", nlohmann::json::array({
                        {{"from", "human"}, {"value", "what is 2+2?"}},
                        {{"from", "gpt"}, {"value", "4"}}})}}).dump() << "\n";
                out << nlohmann::json({{"verified", false}, {"conversations", nlohmann::json::array()}}).dump() << "\n";
                out << "not json\n";
            }
            const std::string adapter = (dir / "adapter.json").string();
            nlohmann::json report;
            std::string error;
            CHECK(train_dataset(dataset, adapter, small_config(), report, error));
            CHECK(error.empty());
            CHECK(std::filesystem::exists(adapter));
            CHECK(!std::filesystem::exists(adapter + ".tmp"));
            CHECK(report.at("schema") == "self_training_trainer_report_v1");
            CHECK(report.at("pairs") == 1);
            CHECK(report.at("rows") == 3);
            CHECK(report.at("rejected_rows") == 2);
            CHECK(!report.at("weight_hash").get<std::string>().empty());
            CHECK(report.at("final_loss").get<double>() <= report.at("initial_loss").get<double>());
            weights loaded;
            CHECK(load(adapter, loaded, error));
            // Determinism: the same dataset gives byte-identical weights.
            const std::string adapter2 = (dir / "adapter2.json").string();
            nlohmann::json report2;
            CHECK(train_dataset(dataset, adapter2, small_config(), report2, error));
            std::ifstream a(adapter, std::ios::binary);
            std::ifstream b(adapter2, std::ios::binary);
            const std::string ab((std::istreambuf_iterator<char>(a)), std::istreambuf_iterator<char>());
            const std::string bb((std::istreambuf_iterator<char>(b)), std::istreambuf_iterator<char>());
            CHECK(ab == bb);
            CHECK(report.at("weight_hash") == report2.at("weight_hash"));
            // No verified pair: refused, and no adapter is left behind.
            const std::string empty_dataset = (dir / "empty.jsonl").string();
            {
                std::ofstream out(empty_dataset, std::ios::binary | std::ios::trunc);
                out << nlohmann::json({{"verified", false}}).dump() << "\n";
            }
            const std::string refused_adapter = (dir / "refused.json").string();
            CHECK(!train_dataset(empty_dataset, refused_adapter, small_config(), report, error));
            CHECK(!error.empty());
            CHECK(!std::filesystem::exists(refused_adapter));
            CHECK(!std::filesystem::exists(refused_adapter + ".tmp"));
            CHECK(!train_dataset((dir / "missing.jsonl").string(), refused_adapter, small_config(), report, error));
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
        // Refusals: invalid configuration and malformed pairs throw.
        {
            bool threw = false;
            config bad;
            bad.features = 0;
            try { train({}, bad); } catch (const std::invalid_argument &) { threw = true; }
            CHECK(threw);
            threw = false;
            try { collect_pairs({}, bad); } catch (const std::invalid_argument &) { threw = true; }
            CHECK(threw);
            threw = false;
            config cfg = small_config();
            cfg.learning_rate = 0.0f;
            try { train(separable(), cfg); } catch (const std::invalid_argument &) { threw = true; }
            CHECK(threw);
            threw = false;
            try { train({{std::vector<float>{1.0f}, 0.0f, "k", "s"}}, small_config()); } catch (const std::invalid_argument &) { threw = true; }
            CHECK(threw);
            threw = false;
            try { train({{std::vector<float>{1.0f, 0.0f}, 2.0f, "k", "s"}}, small_config()); } catch (const std::invalid_argument &) { threw = true; }
            CHECK(threw);
            threw = false;
            try { forward(weights{}, {1.0f}); } catch (const std::invalid_argument &) { threw = true; }
            CHECK(threw);
        }

        std::printf("PASS self_trainer checks=%u no_GPU=true\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL self_trainer checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
