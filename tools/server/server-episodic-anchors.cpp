#include "server-episodic-anchors.h"

#include "nlohmann/json.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <set>

namespace server_episodic {

namespace {

const std::set<std::string> & stop_words() {
    static const std::set<std::string> words = {
        "the", "a", "an", "and", "but", "or", "if", "then", "so", "i", "we", "you",
        "it", "this", "that", "these", "those", "what", "when", "where", "who",
        "why", "how", "yes", "no", "okay", "ok", "let", "lets", "hi", "hello",
        "for", "of", "is", "are", "was", "were", "be", "to", "in", "on", "at",
        "by", "with", "from", "as", "not", "do", "does", "did", "can", "could",
        "should", "would", "will", "may", "might", "must", "please", "noted",
    };
    return words;
}

std::string lower(std::string value) {
    for (auto & ch : value) ch = char(std::tolower((unsigned char) ch));
    return value;
}

std::string trim(const std::string & value) {
    size_t begin = 0, end = value.size();
    while (begin < end && std::isspace((unsigned char) value[begin])) ++begin;
    while (end > begin && std::isspace((unsigned char) value[end - 1])) --end;
    return value.substr(begin, end - begin);
}

bool has_digit(const std::string & token) {
    for (const char ch : token) {
        if (std::isdigit((unsigned char) ch)) return true;
    }
    return false;
}

bool is_capitalized(const std::string & token) {
    return token.size() >= 2 && std::isupper((unsigned char) token[0]);
}

std::vector<std::string> tokenize(const std::string & text) {
    std::vector<std::string> out;
    std::string current;
    for (const char ch : text) {
        const unsigned char u = (unsigned char) ch;
        if (std::isalnum(u) || ch == '_' || ch == '-' || ch == ':' || ch == '/' || ch == '.') {
            current.push_back(ch);
        } else if (!current.empty()) {
            out.push_back(current);
            current.clear();
        }
    }
    if (!current.empty()) out.push_back(current);
    for (auto & token : out) {
        // Strip trailing separators so "shed." becomes "shed".
        while (!token.empty() && !std::isalnum((unsigned char) token.back())) token.pop_back();
    }
    out.erase(std::remove_if(out.begin(), out.end(), [](const std::string & t) { return t.empty(); }), out.end());
    return out;
}

struct raw_anchor {
    size_t turn = 0;
    std::string surface;
    bool quoted = false;
};

std::vector<raw_anchor> extract_anchors(const std::string & text, size_t turn) {
    std::vector<raw_anchor> out;
    size_t cursor = 0;
    while ((cursor = text.find('"', cursor)) != std::string::npos) {
        const size_t close = text.find('"', cursor + 1);
        if (close == std::string::npos) break;
        const std::string span = trim(text.substr(cursor + 1, close - cursor - 1));
        if (!span.empty()) out.push_back({ turn, span, true });
        cursor = close + 1;
    }
    for (const auto & token : tokenize(text)) {
        if (has_digit(token)) {
            out.push_back({ turn, token, false });
        } else if (is_capitalized(token) && stop_words().count(lower(token)) == 0) {
            out.push_back({ turn, token, false });
        }
    }
    return out;
}

std::map<std::string, double> weighted_bag(const std::string & text, const std::string & anchor) {
    std::map<std::string, double> bag;
    for (const auto & token : tokenize(text)) bag[lower(token)] += 1.0;
    for (const auto & token : tokenize(anchor)) bag[lower(token)] += 2.0; // the anchor is the episode identity
    return bag;
}

double cosine(const std::map<std::string, double> & a, const std::map<std::string, double> & b) {
    if (a.empty() || b.empty()) return 0.0;
    double dot = 0.0, norm_a = 0.0, norm_b = 0.0;
    for (const auto & entry : a) {
        norm_a += entry.second * entry.second;
        const auto it = b.find(entry.first);
        if (it != b.end()) dot += entry.second * it->second;
    }
    for (const auto & entry : b) norm_b += entry.second * entry.second;
    if (norm_a <= 0.0 || norm_b <= 0.0) return 0.0;
    return dot / (std::sqrt(norm_a) * std::sqrt(norm_b));
}

bool validate_episode_list(const std::vector<episode> & episodes, std::string * error) {
    std::set<std::string> keys;
    for (size_t i = 0; i < episodes.size(); ++i) {
        const episode & entry = episodes[i];
        if (entry.id != i) {
            if (error) *error = "episode ids are not dense and ordered";
            return false;
        }
        if (entry.key.empty() || entry.anchor.empty()) {
            if (error) *error = "episode has an empty key or anchor";
            return false;
        }
        if (!keys.insert(entry.key).second) {
            if (error) *error = "duplicate episode key";
            return false;
        }
        if (entry.occurrences == 0) {
            if (error) *error = "episode has no occurrences";
            return false;
        }
        if (entry.first_turn > entry.last_turn) {
            if (error) *error = "episode window is inverted";
            return false;
        }
        if (!std::isfinite(entry.score) || entry.score < 0.0) {
            if (error) *error = "episode score must be finite and >= 0";
            return false;
        }
        if (entry.turns.empty() || !std::is_sorted(entry.turns.begin(), entry.turns.end())) {
            if (error) *error = "episode window is empty or unordered";
            return false;
        }
        if (entry.turns.front() > entry.first_turn || entry.turns.back() < entry.last_turn) {
            if (error) *error = "episode window does not cover its anchor";
            return false;
        }
    }
    return true;
}

} // namespace

bool episode_store::ingest(const std::vector<turn> & transcript, const config & cfg,
        std::string * error) {
    if (cfg.max_episodes == 0) {
        if (error) *error = "max episodes must be > 0";
        return false;
    }
    for (const auto & entry : transcript) {
        if (entry.speaker.empty()) {
            if (error) *error = "turn speaker must be non-empty";
            return false;
        }
        if (entry.text.empty()) {
            if (error) *error = "turn text must be non-empty";
            return false;
        }
    }
    std::vector<episode> episodes;
    std::map<std::string, size_t> index_by_key;
    for (size_t t = 0; t < transcript.size(); ++t) {
        for (const auto & hit : extract_anchors(transcript[t].text, t)) {
            const std::string key = lower(trim(hit.surface));
            if (key.empty()) continue;
            const auto it = index_by_key.find(key);
            if (it == index_by_key.end()) {
                if (episodes.size() >= cfg.max_episodes) {
                    if (error) *error = "episode store is full";
                    return false;
                }
                episode entry;
                entry.key = key;
                entry.anchor = hit.surface;
                entry.first_turn = t;
                entry.last_turn = t;
                entry.quoted = hit.quoted ? 1 : 0;
                index_by_key[key] = episodes.size();
                episodes.push_back(entry);
            } else {
                episode & entry = episodes[it->second];
                ++entry.occurrences;
                if (hit.quoted) ++entry.quoted;
                entry.first_turn = std::min(entry.first_turn, t);
                entry.last_turn = std::max(entry.last_turn, t);
            }
        }
    }
    // Windows are the union over all occurrences, clamped to the transcript.
    for (auto & entry : episodes) {
        const size_t begin = entry.first_turn >= cfg.window_before ? entry.first_turn - cfg.window_before : 0;
        const size_t end = std::min(transcript.size() - 1, entry.last_turn + cfg.window_after);
        entry.turns.clear();
        entry.text.clear();
        for (size_t t = begin; t <= end; ++t) {
            entry.turns.push_back(t);
            entry.text += transcript[t].speaker + ": " + transcript[t].text + "\n";
        }
        entry.score = double(entry.occurrences) + 0.5 * double(entry.quoted);
    }
    std::sort(episodes.begin(), episodes.end(), [](const episode & a, const episode & b) {
        if (a.first_turn != b.first_turn) return a.first_turn < b.first_turn;
        return a.key < b.key;
    });
    for (size_t i = 0; i < episodes.size(); ++i) episodes[i].id = i;
    episodes_ = std::move(episodes);
    return true;
}

std::vector<size_t> episode_store::retrieve(const std::string & query, size_t top_k,
        double min_similarity) const {
    std::vector<size_t> out;
    if (top_k == 0) return out;
    min_similarity = std::max(0.0, std::min(1.0, min_similarity));
    const std::map<std::string, double> query_bag = weighted_bag(query, "");
    if (query_bag.empty()) return out;
    std::vector<std::pair<double, size_t>> scored;
    for (const auto & entry : episodes_) {
        const std::map<std::string, double> episode_bag = weighted_bag(entry.text, entry.anchor);
        const double similarity = cosine(query_bag, episode_bag);
        if (similarity >= min_similarity) scored.push_back({ similarity, entry.id });
    }
    std::sort(scored.begin(), scored.end(), [](const auto & a, const auto & b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    for (size_t i = 0; i < scored.size() && i < top_k; ++i) out.push_back(scored[i].second);
    return out;
}

bool episode_store::restore(const std::vector<episode> & episodes, std::string * error) {
    if (!validate_episode_list(episodes, error)) return false;
    episodes_ = episodes;
    return true;
}

std::string serialize_episodes(const std::vector<episode> & episodes) {
    nlohmann::json list = nlohmann::json::array();
    for (const auto & entry : episodes) {
        list.push_back({
            { "id", entry.id },
            { "key", entry.key },
            { "anchor", entry.anchor },
            { "first_turn", entry.first_turn },
            { "last_turn", entry.last_turn },
            { "occurrences", entry.occurrences },
            { "quoted", entry.quoted },
            { "score", entry.score },
            { "turns", entry.turns },
            { "text", entry.text },
        });
    }
    return nlohmann::json{
        { "schema", "episodic_anchors_v1" },
        { "count", episodes.size() },
        { "episodes", list },
    }.dump();
}

bool parse_episodes(const std::string & text, std::vector<episode> & out, std::string * error) {
    out.clear();
    nlohmann::json doc;
    try {
        doc = nlohmann::json::parse(text);
    } catch (const std::exception &) {
        if (error) *error = "episodic payload is not valid JSON";
        return false;
    }
    try {
        if (doc.at("schema") != "episodic_anchors_v1") {
            if (error) *error = "unknown episodic schema";
            return false;
        }
        const auto & list = doc.at("episodes");
        if (!list.is_array()) {
            if (error) *error = "episodic payload has no episode list";
            return false;
        }
        if (doc.at("count").get<size_t>() != list.size()) {
            if (error) *error = "episodic payload is incomplete";
            return false;
        }
        std::vector<episode> parsed;
        for (const auto & item : list) {
            episode entry;
            entry.id = item.at("id").get<size_t>();
            entry.key = item.at("key").get<std::string>();
            entry.anchor = item.at("anchor").get<std::string>();
            entry.first_turn = item.at("first_turn").get<size_t>();
            entry.last_turn = item.at("last_turn").get<size_t>();
            entry.occurrences = item.at("occurrences").get<size_t>();
            entry.quoted = item.at("quoted").get<size_t>();
            entry.score = item.at("score").get<double>();
            entry.turns = item.at("turns").get<std::vector<size_t>>();
            entry.text = item.at("text").get<std::string>();
            parsed.push_back(std::move(entry));
        }
        if (!validate_episode_list(parsed, error)) return false;
        out = std::move(parsed);
    } catch (const std::exception &) {
        if (error) *error = "malformed episodic payload";
        return false;
    }
    return true;
}

bool save_to_identity(server_identity::profile_store & store,
        const std::vector<episode> & episodes, std::string * error) {
    return store.set("episodic", "anchors", serialize_episodes(episodes), error);
}

bool load_from_identity(const server_identity::profile_store & store,
        std::vector<episode> & out, std::string * error) {
    const std::string payload = store.get("episodic", "anchors");
    if (payload.empty()) {
        if (error) *error = "episodic layer has no anchor payload";
        return false;
    }
    return parse_episodes(payload, out, error);
}

namespace {

int64_t session_now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
}

constexpr size_t kMaxIdentityBytes = 4 * 1024 * 1024;
const char kPersistWork[] = "episodic.persist";

} // namespace

bool session_store::open(const std::string & path, const session_config & cfg, std::string * error) {
    enabled_ = cfg.enabled;
    cfg_ = cfg;
    path_ = path;
    dma_ = server_dma::scheduler(cfg_.dma);
    if (!enabled_) return true;
    try {
        const auto file = std::filesystem::u8path(path_);
        if (std::filesystem::exists(file)) {
            std::ifstream in(file, std::ios::binary);
            if (!in) {
                if (error) *error = "episodic identity store cannot be read";
                return false;
            }
            std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            if (text.size() > kMaxIdentityBytes) {
                if (error) *error = "episodic identity store is oversized";
                return false;
            }
            if (!identity_.parse(text, error)) return false;
            const std::string payload = identity_.get("episodic", "anchors");
            if (!payload.empty()) {
                std::vector<episode> loaded;
                if (!parse_episodes(payload, loaded, error)) return false;
                if (!episodes_.restore(loaded, error)) return false;
            }
        } else {
            // A fresh profile still has to be coherent: the identity layer
            // carries the name and schema version.
            if (!identity_.set("identity", "name", "episodic-anchors", error)) return false;
            if (!identity_.set("identity", "schema_version", "1", error)) return false;
        }
        return true;
    } catch (const std::exception & ex) {
        if (error) *error = ex.what();
        return false;
    }
}

bool session_store::observe(const std::vector<turn> & transcript, std::string * error) {
    if (!enabled_ || transcript.empty()) return true;
    if (!episodes_.ingest(transcript, cfg_.ingest, error)) return false;
    // The persistence is directed work: the dual-pulse scheduler emits it at
    // the next period, and since it owns no thread the pulse is executed here.
    dma_.enqueue_directed(kPersistWork);
    for (const auto & pulse : dma_.tick(session_now_ms())) {
        if (pulse.work_id != kPersistWork) continue;
        if (!persist(error)) return false;
        ++persistence_pulses_;
    }
    return true;
}

std::vector<episode> session_store::retrieve(const std::string & query, size_t top_k,
        double min_similarity) const {
    std::vector<episode> out;
    if (!enabled_) return out;
    for (const size_t id : episodes_.retrieve(query, top_k, min_similarity)) {
        out.push_back(episodes_.episodes()[id]);
    }
    return out;
}

bool session_store::persist(std::string * error) {
    if (!save_to_identity(identity_, episodes_.episodes(), error)) return false;
    try {
        const auto path = std::filesystem::u8path(path_);
        if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
        const auto temp = std::filesystem::u8path(path_ + ".tmp");
        const std::string text = identity_.serialize();
        {
            std::ofstream out(temp, std::ios::binary | std::ios::trunc);
            if (!out) {
                if (error) *error = "episodic identity store cannot be written";
                return false;
            }
            out.write(text.data(), std::streamsize(text.size()));
            out.flush();
            if (!out) {
                if (error) *error = "episodic identity store write failed";
                return false;
            }
        }
        std::error_code ec;
        std::filesystem::remove(path, ec); // Windows rename does not replace
        std::filesystem::rename(temp, path, ec);
        if (ec) {
            std::filesystem::remove(temp, ec);
            if (error) *error = "episodic identity store publish failed";
            return false;
        }
        return true;
    } catch (const std::exception & ex) {
        if (error) *error = ex.what();
        return false;
    }
}

} // namespace server_episodic
