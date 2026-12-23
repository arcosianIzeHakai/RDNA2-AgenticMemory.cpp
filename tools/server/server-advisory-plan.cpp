#include "server-advisory-plan.h"

#include "hash/hash.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>

namespace server_advisory_plan {
namespace {

using server_memory_archive::json;
constexpr const char * plan_kind = "runtime_advisory_plan_v1";
constexpr size_t max_profiles = 32;

bool valid_sha256(const std::string & value) {
    return value.size() == 64 && std::all_of(value.begin(), value.end(), [](unsigned char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    });
}

bool finite_positive(const std::optional<double> & value) {
    return value.has_value() && std::isfinite(*value) && *value > 0.0;
}

double median(std::vector<double> values) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const size_t middle = values.size() / 2;
    return values.size() % 2 ? values[middle] : (values[middle - 1] + values[middle]) / 2.0;
}

json numeric_or_missing(const std::optional<double> & value, const char * units) {
    if (!finite_positive(value)) return "not_recorded";
    return json{{"value", *value}, {"units", units}};
}

json bytes_or_missing(const std::optional<uint64_t> & value) {
    return value ? json{{"value", *value}, {"units", "bytes"}} : json("not_recorded");
}

std::string string_field(const json & value, const char * key) {
    return value.is_object() && value.contains(key) && value.at(key).is_string()
            ? value.at(key).get<std::string>() : std::string();
}

uint64_t uint_field(const json & value, const char * key) {
    if (!value.is_object() || !value.contains(key) || !value.at(key).is_number_integer()) return 0;
    try {
        const int64_t parsed = value.at(key).get<int64_t>();
        return parsed >= 0 ? static_cast<uint64_t>(parsed) : 0;
    } catch (...) {
        return 0;
    }
}

std::optional<double> double_field(const json & value, const char * key) {
    if (!value.is_object() || !value.contains(key) || !value.at(key).is_number()) return std::nullopt;
    return value.at(key).get<double>();
}

std::optional<uint64_t> optional_uint_field(const json & value, const char * key) {
    if (!value.is_object() || !value.contains(key) || !value.at(key).is_number_integer()) return std::nullopt;
    try {
        const int64_t parsed = value.at(key).get<int64_t>();
        return parsed >= 0 ? std::optional<uint64_t>(static_cast<uint64_t>(parsed)) : std::nullopt;
    } catch (...) {
        return std::nullopt;
    }
}

std::optional<uint32_t> gpu_layers_field(const json & scope) {
    if (!scope.is_object() || !scope.contains("effective_config") || !scope.at("effective_config").is_object() ||
            !scope.at("effective_config").contains("n_gpu_layers") ||
            !scope.at("effective_config").at("n_gpu_layers").is_number_integer()) return std::nullopt;
    try {
        const int64_t layers = scope.at("effective_config").at("n_gpu_layers").get<int64_t>();
        return layers >= 0 && static_cast<uint64_t>(layers) <= std::numeric_limits<uint32_t>::max()
                ? std::optional<uint32_t>(static_cast<uint32_t>(layers)) : std::nullopt;
    } catch (...) {
        return std::nullopt;
    }
}

bool telemetry_matches_scope(const json & payload, const input & measured) {
    if (!payload.is_object() || string_field(payload, "schema") != "runtime_performance_v1" ||
            !payload.contains("scope") || !payload.at("scope").is_object()) return false;
    const auto & scope = payload.at("scope");
    return string_field(scope, "hardware_fingerprint") == measured.hardware_fingerprint &&
            string_field(scope, "model_identity") == measured.model_identity &&
            string_field(scope, "quantization") == measured.quantization &&
            uint_field(scope, "context_tokens") == measured.context_tokens &&
            payload.contains("metrics") && payload.at("metrics").is_object();
}

bool read_performance_source(server_memory_archive::archive & archive,
        const server_memory_archive::identity & id, const std::string & branch_id,
        const std::string & source_id, const input & measured, json & payload, std::string & error) {
    std::string kind;
    bool found = false;
    bool visible_in_branch = false;
    if (!archive.get_source_kind(id, branch_id, source_id, kind, found, visible_in_branch, error) ||
            !found || !visible_in_branch || kind != "runtime_performance_v1") {
        if (error.empty()) error = "advisory evidence is not an archived runtime performance event";
        return false;
    }
    if (!archive.get_json_bounded(id, branch_id, source_id, 256 * 1024, payload, error) ||
            !telemetry_matches_scope(payload, measured)) {
        if (error.empty()) error = "archived runtime performance event does not match the advisory scope";
        return false;
    }
    return true;
}

std::string scope_digest(const input & measured) {
    const std::string canonical = json{{"hardware_fingerprint", measured.hardware_fingerprint},
            {"model_identity", measured.model_identity}, {"quantization", measured.quantization},
            {"context_tokens", measured.context_tokens},
            {"effective_config_sha256", measured.effective_config_sha256}}.dump();
    return hash_sha256_hex(canonical.data(), canonical.size());
}

bool citation_verified(const json & receipt, const std::string & source_id) {
    if (!receipt.is_object() || !receipt.contains("citations") || !receipt.at("citations").is_array()) return false;
    for (const auto & item : receipt.at("citations")) {
        if (item.is_object() && item.contains("source_id") && item.at("source_id").is_string() &&
                item.at("source_id").get<std::string>() == source_id) {
            return item.contains("status") && item.at("status").is_string() &&
                    item.at("status").get<std::string>() == "verified";
        }
    }
    return false;
}

} // namespace

advisory build(const input & measured) {
    advisory out;
    if (measured.hardware_fingerprint.empty() || measured.hardware_fingerprint.size() > 512 ||
            measured.model_identity.empty() || measured.model_identity.size() > 512 ||
            measured.quantization.empty() || measured.quantization.size() > 128 ||
            measured.context_tokens == 0 || !valid_sha256(measured.effective_config_sha256) ||
            measured.measured_profiles.size() > max_profiles || measured.preset_observations.size() > max_profiles) {
        out.payload = {{"schema", plan_kind}, {"status", "invalid_input"},
                {"preset_changes", false}, {"not_recorded", json::array()}};
        return out;
    }

    out.scope_key = scope_digest(measured);
    json measurements = json::array();
    json recommendations = json::array();
    json not_recorded = json::array();
    json dense_preset_rankings = json::array();
    std::set<std::string> evidence_ids;

    for (const auto & profile : measured.measured_profiles) {
        if (profile.volume_profile.size() > 128) continue;
        if (!profile.source_id.empty() && profile.source_id.size() <= 128) evidence_ids.insert(profile.source_id);

        json item = {
            {"source_id", profile.source_id.empty() ? json("not_recorded") : json(profile.source_id)},
            {"volume_profile", profile.volume_profile.empty() ? json("not_recorded") : json(profile.volume_profile)},
            {"prefill_ms", numeric_or_missing(profile.prefill_ms, "ms")},
            {"decode_ms", numeric_or_missing(profile.decode_ms, "ms")},
            {"kv_bytes", bytes_or_missing(profile.kv_bytes)},
            {"offload_bytes", bytes_or_missing(profile.offload_bytes)},
            {"volume_read_ms", numeric_or_missing(profile.volume_read_ms, "ms")},
        };
        for (const char * field : {"prefill_ms", "decode_ms", "kv_bytes", "offload_bytes", "volume_read_ms"}) {
            if (item.at(field) == "not_recorded") not_recorded.push_back(field);
        }
        measurements.push_back(std::move(item));

        if (finite_positive(profile.prefill_ms) && finite_positive(profile.decode_ms) &&
                *profile.prefill_ms > *profile.decode_ms) {
            recommendations.push_back({
                {"action", "Measure prompt-prefix reuse and prefill-stage I/O under the same effective configuration."},
                {"reason", "The recorded prefill duration exceeds the recorded decode duration."},
                {"source_id", profile.source_id.empty() ? json("not_recorded") : json(profile.source_id)},
                {"observed", {{"prefill_ms", *profile.prefill_ms}, {"decode_ms", *profile.decode_ms}}},
                {"scope", "advisory measurement only; settings remain fixed"}});
        }
        if (profile.offload_bytes && *profile.offload_bytes > 0) {
            recommendations.push_back({
                {"action", "Measure device-residency and transfer stages while keeping the current settings fixed."},
                {"reason", "The recorded profile contains nonzero offload bytes; transfer duration was not inferred."},
                {"source_id", profile.source_id.empty() ? json("not_recorded") : json(profile.source_id)},
                {"observed", {{"offload_bytes", *profile.offload_bytes}}},
                {"scope", "advisory measurement only; settings remain fixed"}});
        }
        if (!profile.volume_profile.empty() && finite_positive(profile.volume_read_ms)) {
            recommendations.push_back({
                {"action", "Repeat stage timing with the same volume profile and a recorded cache state."},
                {"reason", "A read duration is recorded for the named volume profile; no throughput gain is estimated."},
                {"source_id", profile.source_id.empty() ? json("not_recorded") : json(profile.source_id)},
                {"observed", {{"volume_profile", profile.volume_profile}, {"volume_read_ms", *profile.volume_read_ms}}},
                {"scope", "advisory measurement only; settings remain fixed"}});
        }
    }

    struct ranked_profile {
        std::vector<double> prefill_rates;
        std::vector<double> decode_rates;
        std::vector<std::string> source_ids;
        uint64_t prompt_tokens = 0;
        uint64_t generated_tokens = 0;
        size_t cached_observations = 0;
        std::optional<uint32_t> gpu_layers;
        bool gpu_layers_conflict = false;
    };
    std::map<std::string, ranked_profile> profiles_by_config;
    for (const auto & observation : measured.preset_observations) {
        // A profile from another GPU, model, quant or context is not a
        // comparable dense preset. Missing timings are also never guessed.
        if (observation.source_id.empty() || observation.source_id.size() > 128 ||
                observation.hardware_fingerprint != measured.hardware_fingerprint ||
                observation.model_identity != measured.model_identity ||
                observation.quantization != measured.quantization ||
                observation.context_tokens != measured.context_tokens ||
                !valid_sha256(observation.effective_config_sha256) ||
                !finite_positive(observation.prefill_tokens_per_second) ||
                !finite_positive(observation.decode_tokens_per_second) ||
                observation.prompt_tokens_processed == 0 || observation.generated_tokens == 0) {
            continue;
        }
        auto & ranked = profiles_by_config[observation.effective_config_sha256];
        if (observation.prompt_tokens_processed > std::numeric_limits<uint64_t>::max() - ranked.prompt_tokens ||
                observation.generated_tokens > std::numeric_limits<uint64_t>::max() - ranked.generated_tokens) {
            continue;
        }
        ranked.prefill_rates.push_back(*observation.prefill_tokens_per_second);
        ranked.decode_rates.push_back(*observation.decode_tokens_per_second);
        ranked.source_ids.push_back(observation.source_id);
        ranked.prompt_tokens += observation.prompt_tokens_processed;
        ranked.generated_tokens += observation.generated_tokens;
        ranked.cached_observations += observation.cached_tokens > 0 ? 1 : 0;
        if (observation.gpu_layers) {
            if (ranked.gpu_layers && *ranked.gpu_layers != *observation.gpu_layers) {
                // An effective-config hash should identify one layer count.
                // If archived rows disagree, do not let iteration order pick
                // which value the advisory reports.
                ranked.gpu_layers_conflict = true;
            } else {
                ranked.gpu_layers = observation.gpu_layers;
            }
        }
        evidence_ids.insert(observation.source_id);
    }

    struct ranking_row {
        std::string config_sha256;
        ranked_profile * data = nullptr;
        double prefill_tps = 0.0;
        double decode_tps = 0.0;
    };
    std::vector<ranking_row> ranking_rows;
    ranking_rows.reserve(profiles_by_config.size());
    for (auto & entry : profiles_by_config) {
        ranking_rows.push_back({entry.first, &entry.second,
                median(entry.second.prefill_rates), median(entry.second.decode_rates)});
    }
    std::sort(ranking_rows.begin(), ranking_rows.end(), [](const auto & left, const auto & right) {
        if (left.decode_tps != right.decode_tps) return left.decode_tps > right.decode_tps;
        if (left.prefill_tps != right.prefill_tps) return left.prefill_tps > right.prefill_tps;
        return left.config_sha256 < right.config_sha256;
    });
    for (size_t i = 0; i < ranking_rows.size() && i < 8; ++i) {
        auto & row = ranking_rows[i];
        auto & ranked = *row.data;
        std::sort(ranked.source_ids.begin(), ranked.source_ids.end());
        ranked.source_ids.erase(std::unique(ranked.source_ids.begin(), ranked.source_ids.end()), ranked.source_ids.end());
        dense_preset_rankings.push_back({
            {"rank", i + 1},
            {"effective_config_sha256", row.config_sha256},
            {"gpu_layers", ranked.gpu_layers && !ranked.gpu_layers_conflict
                    ? json(*ranked.gpu_layers) : json("not_recorded")},
            {"median_prefill_tokens_per_second", row.prefill_tps},
            {"median_decode_tokens_per_second", row.decode_tps},
            {"observations", ranked.decode_rates.size()},
            {"cached_prefix_observations", ranked.cached_observations},
            {"prompt_tokens_processed", ranked.prompt_tokens},
            {"generated_tokens", ranked.generated_tokens},
            {"evidence_sources", ranked.source_ids},
            {"complex_workload_qualification", "not_recorded"},
            {"scope", "matched hardware/model/quant/context; read-only advisory; no preset changes"},
        });
    }

    out.payload = {{"schema", plan_kind}, {"status", "advisory"}, {"preset_changes", false},
            {"scope", {{"hardware_fingerprint", measured.hardware_fingerprint},
                       {"model_identity", measured.model_identity}, {"quantization", measured.quantization},
                       {"context_tokens", measured.context_tokens},
                       {"effective_config_sha256", measured.effective_config_sha256},
                       {"scope_key", out.scope_key}}},
            {"measurements", std::move(measurements)}, {"not_recorded", std::move(not_recorded)},
            {"dense_preset_rankings", std::move(dense_preset_rankings)},
            {"recommendations", std::move(recommendations)},
            {"evidence_sources", json::array()}};
    for (const auto & source_id : evidence_ids) out.payload["evidence_sources"].push_back(source_id);

    const std::string payload_bytes = out.payload.dump();
    out.source_key = hash_sha256_hex(payload_bytes.data(), payload_bytes.size());
    return out;
}

bool persist(server_memory_archive::archive & archive, const server_memory_archive::identity & id,
        const std::string & branch_id, const advisory & item, std::string & source_id, std::string & error) {
    source_id.clear();
    if (!id || branch_id.empty() || branch_id.size() > 512 || !valid_sha256(item.scope_key) ||
            !valid_sha256(item.source_key) || !item.payload.is_object() ||
            !item.payload.contains("schema") || !item.payload.at("schema").is_string() ||
            item.payload.at("schema").get<std::string>() != plan_kind ||
            !item.payload.contains("status") || item.payload.at("status") != "advisory" ||
            !item.payload.contains("preset_changes") || item.payload.at("preset_changes") != false ||
            !item.payload.contains("scope") || !item.payload.at("scope").is_object() ||
            !item.payload.at("scope").contains("scope_key") ||
            item.payload.at("scope").at("scope_key") != item.scope_key ||
            !item.payload.contains("evidence_sources") || !item.payload.at("evidence_sources").is_array() ||
            item.payload.at("evidence_sources").empty() || item.payload.at("evidence_sources").size() > max_profiles) {
        error = "a bounded hardware/model advisory and archived evidence sources are required";
        return false;
    }
    const std::string encoded = item.payload.dump();
    if (hash_sha256_hex(encoded.data(), encoded.size()) != item.source_key) {
        error = "advisory source key does not match its measured payload";
        return false;
    }
    std::vector<std::string> sources;
    std::set<std::string> seen;
    for (const auto & value : item.payload.at("evidence_sources")) {
        if (!value.is_string()) { error = "advisory evidence source IDs are malformed"; return false; }
        const auto source = value.get<std::string>();
        if (source.size() > 128 || !seen.insert(source).second) continue;
        sources.push_back(source);
    }
    if (sources.empty()) { error = "advisory has no exact archive evidence sources"; return false; }
    const auto receipt = archive.verify_citations(id, branch_id, sources);
    for (const auto & source : sources) {
        if (!citation_verified(receipt, source)) {
            error = "advisory evidence source is not verified in this archive branch";
            return false;
        }
    }

    // Citations prove that an ID exists, not that the numeric advisory values
    // came from that event. Rebuild the plan from bounded performance records.
    const auto & scope = item.payload.at("scope");
    input archived;
    archived.hardware_fingerprint = string_field(scope, "hardware_fingerprint");
    archived.model_identity = string_field(scope, "model_identity");
    archived.quantization = string_field(scope, "quantization");
    archived.context_tokens = uint_field(scope, "context_tokens");
    archived.effective_config_sha256 = string_field(scope, "effective_config_sha256");
    if (scope_digest(archived) != item.scope_key || !item.payload.contains("measurements") ||
            !item.payload.at("measurements").is_array() || item.payload.at("measurements").size() > max_profiles) {
        error = "advisory scope or measurement rows are not canonical";
        return false;
    }

    std::map<std::string, json> telemetry_by_source;
    for (const auto & source : sources) {
        json telemetry;
        if (!read_performance_source(archive, id, branch_id, source, archived, telemetry, error)) return false;
        telemetry_by_source.emplace(source, std::move(telemetry));
    }

    for (const auto & row : item.payload.at("measurements")) {
        if (!row.is_object() || !row.contains("source_id") || !row.at("source_id").is_string()) {
            error = "advisory measurement source ID is malformed";
            return false;
        }
        const std::string measured_source = row.at("source_id").get<std::string>();
        const auto found = telemetry_by_source.find(measured_source);
        if (measured_source.empty() || measured_source == "not_recorded" || found == telemetry_by_source.end()) {
            error = "advisory measurement is not linked to archived performance telemetry";
            return false;
        }
        const auto & metrics = found->second.at("metrics");
        if (string_field(found->second.at("scope"), "effective_config_sha256") !=
                archived.effective_config_sha256) {
            error = "advisory measurement came from a different effective configuration";
            return false;
        }
        measurement profile;
        profile.source_id = measured_source;
        profile.volume_profile = string_field(metrics, "volume_profile");
        profile.prefill_ms = double_field(metrics, "prefill_ms");
        profile.decode_ms = double_field(metrics, "decode_ms");
        profile.kv_bytes = optional_uint_field(metrics, "kv_bytes");
        profile.offload_bytes = optional_uint_field(metrics, "offload_bytes");
        profile.volume_read_ms = double_field(metrics, "volume_read_ms");
        archived.measured_profiles.push_back(std::move(profile));
    }

    std::set<std::string> ranking_sources;
    if (!item.payload.contains("dense_preset_rankings") || !item.payload.at("dense_preset_rankings").is_array() ||
            item.payload.at("dense_preset_rankings").size() > 8) {
        error = "dense preset ranking rows are malformed";
        return false;
    }
    for (const auto & ranking : item.payload.at("dense_preset_rankings")) {
        if (!ranking.is_object() || !ranking.contains("evidence_sources") ||
                !ranking.at("evidence_sources").is_array()) {
            error = "dense preset ranking evidence is malformed";
            return false;
        }
        for (const auto & value : ranking.at("evidence_sources")) {
            if (!value.is_string()) {
                error = "dense preset ranking source ID is malformed";
                return false;
            }
            const auto ranked_source = value.get<std::string>();
            if (!telemetry_by_source.count(ranked_source)) {
                error = "dense preset ranking cites telemetry outside its verified evidence set";
                return false;
            }
            ranking_sources.insert(ranked_source);
        }
    }

    for (const auto & source : ranking_sources) {
        const auto & telemetry = telemetry_by_source.at(source);
        const auto & event_scope = telemetry.at("scope");
        const auto & metrics = telemetry.at("metrics");
        preset_observation observation;
        observation.source_id = source;
        observation.hardware_fingerprint = string_field(event_scope, "hardware_fingerprint");
        observation.model_identity = string_field(event_scope, "model_identity");
        observation.quantization = string_field(event_scope, "quantization");
        observation.context_tokens = uint_field(event_scope, "context_tokens");
        observation.effective_config_sha256 = string_field(event_scope, "effective_config_sha256");
        observation.gpu_layers = gpu_layers_field(event_scope);
        observation.prefill_tokens_per_second = double_field(metrics, "prefill_tokens_per_second");
        observation.decode_tokens_per_second = double_field(metrics, "decode_tokens_per_second");
        observation.prompt_tokens_processed = uint_field(metrics, "prompt_tokens_processed");
        observation.generated_tokens = uint_field(metrics, "generated_tokens");
        observation.cached_tokens = uint_field(metrics, "cached_tokens");
        archived.preset_observations.push_back(std::move(observation));
    }

    const auto reconstructed = build(archived);
    if (reconstructed.scope_key != item.scope_key || reconstructed.payload != item.payload ||
            reconstructed.source_key != item.source_key) {
        error = "advisory values do not match their archived performance telemetry";
        return false;
    }
    const std::string dedupe_key = "advisory-v1:" + item.source_key;
    if (!archive.append_auxiliary_event(id, branch_id, "runtime", plan_kind, "advisory",
            dedupe_key, item.payload, source_id, error)) {
        source_id.clear();
        return false;
    }
    return true;
}

} // namespace server_advisory_plan
