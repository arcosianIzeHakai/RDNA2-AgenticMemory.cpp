#pragma once

#include "hash/hash.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <set>
#include <string>
#include <string_view>

namespace server_draft_width_trial {

struct assignment {
    uint32_t width = 0;
    bool candidate = false;
};

struct plan {
    std::string fingerprint;
    std::string salt;
    std::string sha256;
    uint32_t baseline = 0;
    uint32_t candidate = 0;

    assignment assign(const std::string & model_fingerprint, uint32_t configured_width,
            const std::string & profile, const std::string & conversation) const {
        if (model_fingerprint != fingerprint || configured_width != baseline ||
                profile.empty() || conversation.empty()) return {};
        const auto session = nlohmann::json::array({salt, fingerprint, profile, conversation}).dump();
        const bool in_candidate = (hash_sha256(session.data(), session.size())[0] & 1u) != 0;
        return {in_candidate ? candidate : baseline, in_candidate};
    }
};

inline std::optional<plan> parse_plan(std::string_view document) {
    if (document.empty() || document.size() > 4096) return std::nullopt;
    bool unique = true;
    std::set<std::string> keys;
    const auto parsed = nlohmann::json::parse(document.begin(), document.end(),
        [&](int, nlohmann::json::parse_event_t event, nlohmann::json & value) {
            if (event == nlohmann::json::parse_event_t::key) {
                unique &= keys.insert(value.get<std::string>()).second;
            }
            return true;
        }, false);
    if (!unique || !parsed.is_object() || parsed.size() != 5 || !parsed.contains("schema") ||
            !parsed["schema"].is_number_unsigned() || parsed["schema"] != 1 ||
            !parsed.contains("cache_fingerprint") || !parsed["cache_fingerprint"].is_string() ||
            !parsed.contains("allocation_salt") || !parsed["allocation_salt"].is_string() ||
            !parsed.contains("baseline_cap") || !parsed["baseline_cap"].is_number_unsigned() ||
            !parsed.contains("candidate_cap") || !parsed["candidate_cap"].is_number_unsigned()) return std::nullopt;

    const auto baseline = parsed["baseline_cap"].get<uint64_t>();
    const auto candidate = parsed["candidate_cap"].get<uint64_t>();
    if (baseline > 1024 || candidate == 0 || candidate >= baseline) return std::nullopt;
    const auto is_digest = [](const std::string & value) {
        return value.size() == 64 && std::all_of(value.begin(), value.end(), [](unsigned char c) {
            return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        });
    };
    const auto & fingerprint = parsed["cache_fingerprint"].get_ref<const std::string &>();
    const auto & salt = parsed["allocation_salt"].get_ref<const std::string &>();
    if (!is_digest(fingerprint) || !is_digest(salt)) return std::nullopt;
    return plan{fingerprint, salt, hash_sha256_hex(document.data(), document.size()), uint32_t(baseline), uint32_t(candidate)};
}

inline std::optional<plan> read_plan(const std::filesystem::path & path) {
    std::array<char, 4097> buffer;
    std::ifstream stream(path, std::ios::binary);
    if (!stream) return std::nullopt;
    stream.read(buffer.data(), buffer.size());
    if (stream.bad() || !stream.eof()) return std::nullopt;
    return parse_plan(std::string_view(buffer.data(), static_cast<size_t>(stream.gcount())));
}

} // namespace server_draft_width_trial
