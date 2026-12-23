#pragma once

#include "server-memory-archive.h"
#include "server-tool-evolution.h"
#include "server-skill-storage.h"

#include <array>
#include <cstring>
#include <set>
#include <vector>

namespace server_tool_evolution_host {
using nlohmann::json;
namespace durable = server_skill_storage;

inline std::string scope_key(const std::string & profile, const std::string & workspace) {
    return durable::sha256(json::array({profile, workspace}).dump());
}

// RFC 2104 / SHA-256. Use the existing vendor digest implementation. The
// review credential stays in the trusted parent and is never staged with
// compiler input, worker artifacts or replay fixtures.
inline std::string review_mac(const std::string & key, const json & payload) {
    if (key.empty()) return {};
    std::array<unsigned char, 64> normalized{}, inner{}, outer{};
    if (key.size() > normalized.size()) {
        sha256_hash(normalized.data(), reinterpret_cast<const unsigned char *>(key.data()), key.size());
    } else {
        std::memcpy(normalized.data(), key.data(), key.size());
    }
    for (size_t i = 0; i < normalized.size(); ++i) {
        inner[i] = normalized[i] ^ 0x36;
        outer[i] = normalized[i] ^ 0x5c;
    }
    const std::string message = "rdna2-tool-review-v1\n" + payload.dump();
    std::array<unsigned char, 32> digest{};
    sha256_t ctx;
    sha256_init(&ctx);
    sha256_update(&ctx, inner.data(), inner.size());
    sha256_update(&ctx, reinterpret_cast<const unsigned char *>(message.data()), message.size());
    sha256_final(&ctx, digest.data());
    sha256_init(&ctx);
    sha256_update(&ctx, outer.data(), outer.size());
    sha256_update(&ctx, digest.data(), digest.size());
    sha256_final(&ctx, digest.data());
    std::string hex;
    hex.reserve(digest.size() * 2);
    for (const auto byte : digest) {
        hex.push_back("0123456789abcdef"[byte >> 4]);
        hex.push_back("0123456789abcdef"[byte & 15]);
    }
    return hex;
}

inline bool equal_mac(const std::string & a, const std::string & b) {
    if (a.size() != 64 || b.size() != a.size()) return false;
    unsigned char difference = 0;
    for (size_t i = 0; i < a.size(); ++i) difference |= static_cast<unsigned char>(a[i] ^ b[i]);
    return difference == 0;
}

inline json sign_review(const server_tool_evolution::candidate & candidate, const std::string & scope,
        const std::string & reviewer, bool approve, const std::string & note, const std::string & key) {
    json result{{"schema", "tool_evolution_review_v1"}, {"scope_sha256", scope},
            {"candidate_sha256", candidate.content_sha256}, {"fixtures_sha256", candidate.fixtures_sha256},
            {"replay_receipts_sha256", server_tool_evolution::evolution_loop::replay_receipts_hash(candidate)},
            {"reviewer", reviewer}, {"approve", approve}, {"note_sha256", durable::sha256(note)}};
    result["authentication"] = review_mac(key, result);
    return result;
}

inline bool verify_review(const server_tool_evolution::candidate & candidate, const std::string & scope,
        const std::string & reviewer, bool approve, const std::string & note, const std::string & key,
        const json & receipt, std::string & error) {
    const auto expected = sign_review(candidate, scope, reviewer, approve, note, key);
    if (!receipt.is_object() || receipt.size() != expected.size() || !receipt.contains("authentication") ||
            !receipt.at("authentication").is_string()) {
        error = "invalid reviewer receipt";
        return false;
    }
    auto got_body = receipt;
    got_body.erase("authentication");
    auto expected_body = expected;
    expected_body.erase("authentication");
    if (got_body != expected_body || !equal_mac(receipt.at("authentication").get<std::string>(),
            expected.at("authentication").get<std::string>())) {
        error = "review approval does not authenticate under the current scope and reviewer";
        return false;
    }
    error.clear();
    return true;
}

inline json parse_strict(const std::string & text) {
    std::vector<std::set<std::string>> keys;
    return json::parse(text, [&keys](int, json::parse_event_t event, json & value) {
        if (event == json::parse_event_t::object_start) keys.emplace_back();
        if (event == json::parse_event_t::key && !keys.back().insert(value.get<std::string>()).second)
            throw std::runtime_error("duplicate JSON key");
        if (event == json::parse_event_t::object_end) keys.pop_back();
        return true;
    });
}

// Admit only runtime-created tool receipts, not arbitrary chat text or a
// caller-supplied expected outcome. The archive authenticates the branch
// membership and raw blob on each replay/review/invocation verification.
inline bool read_fixture(server_memory_archive::archive & archive, const server_memory_archive::identity & owner,
        const std::string & workspace, const std::string & source,
        server_tool_evolution::replay_fixture & out, std::string & error) {
    error.clear();
    out = {};
    if (!owner || source.empty()) { error = "fixture needs a scoped archive source"; return false; }
    try {
        auto scan = archive.open_source_scan(owner, owner.branch_id, error);
        if (!scan) return false;
        server_memory_archive::source_metadata meta;
        bool found = false;
        if (!scan->find(source, meta, found, error) || !found) {
            error = "fixture source is not in this archive branch";
            return false;
        }
        const bool native = meta.kind == "runtime_archive_call_v1" && meta.role == "runtime" && meta.status == "completed";
        const bool read_only = meta.kind == "read_only_tool_replay_v2" && meta.role == "tool" && meta.status == "success";
        const bool executed = meta.kind == "runtime_executed_tool_v1" && meta.role == "runtime" && meta.status == "success";
        if (!native && !read_only && !executed) { error = "fixture source is not a verified runtime tool result"; return false; }
        // A replay fixture has existing component limits of 64 KiB per exact
        // argument and result. A larger original remains safely in the archive.
        server_memory_archive::json raw;
        if (!archive.get_json_bounded(owner, owner.branch_id, source, 256 * 1024, raw, error)) return false;
        const auto record = parse_strict(raw.dump());
        std::string tool;
        std::string capability;
        if (executed) {
            if (record.at("schema") != "runtime_executed_tool_v1" ||
                    record.at("profile_id") != owner.profile_id || record.at("conversation_id") != owner.conversation_id ||
                    record.at("branch_id") != owner.branch_id || record.at("workspace_root") != workspace ||
                    !record.at("result_success").get<bool>() || record.at("call_id").get<std::string>().empty())
                throw std::runtime_error("executed tool receipt scope or success differs");
            capability = record.at("capability").get<std::string>();
            if (capability != "memory_write" && capability != "process_exec" && capability != "network_local" && capability != "workspace_write")
                throw std::runtime_error("unsupported executed tool receipt capability");
            tool = record.at("tool_name").get<std::string>();
            out.args = parse_strict(record.at("arguments_bytes").get<std::string>());
            if (!parse_strict(record.at("effective_arguments_bytes").get<std::string>()).is_object())
                throw std::runtime_error("executed tool receipt effective arguments are invalid");
            out.expected_result = record.at("result");
            if (!out.expected_result.is_object() || out.expected_result.value("isError", false) ||
                    (out.expected_result.contains("ok") && out.expected_result.at("ok") == false) ||
                    out.expected_result.at("capability").at("capability") != capability)
                throw std::runtime_error("executed tool receipt records a failed or mismatched call");
        } else if (native) {
            if (record.at("schema") != 1) throw std::runtime_error("unsupported native tool receipt");
            const auto & call = record.at("call").at("function");
            tool = call.at("name").get<std::string>();
            out.args = parse_strict(call.at("arguments").get<std::string>());
            out.expected_result = record.at("result");
            if (out.expected_result.is_object() &&
                    (out.expected_result.value("isError", false) ||
                     (out.expected_result.contains("ok") && out.expected_result.at("ok") == false)))
                throw std::runtime_error("runtime tool receipt records a failed call");
        } else {
            if (record.at("schema") != "read_only_tool_replay_v2" ||
                    record.at("profile_id") != owner.profile_id ||
                    record.at("conversation_id") != owner.conversation_id ||
                    record.at("branch_id") != owner.branch_id || !record.at("result_success").get<bool>() ||
                    record.at("workspace_root") != workspace) throw std::runtime_error("read-only tool receipt scope differs");
            tool = record.at("tool_name").get<std::string>();
            out.args = parse_strict(record.at("arguments_bytes").get<std::string>());
            const auto bytes = record.at("result_bytes").get<std::string>();
            const auto & receipt = record.at("receipt");
            if (receipt.at("result_sha256") != durable::sha256(bytes)) throw std::runtime_error("tool receipt result digest differs");
            try { out.expected_result = parse_strict(bytes); }
            catch (const json::parse_error &) { out.expected_result = bytes; }
        }
        if (tool.empty() || !out.args.is_object() || out.args.dump().size() > 64 * 1024 ||
                out.expected_result.dump().size() > 64 * 1024) throw std::runtime_error("tool fixture exceeds exact replay admission");
        out.provenance = {{"schema", "tool_evolution_fixture_v1"}, {"profile_id", owner.profile_id},
                {"conversation_id", owner.conversation_id}, {"branch_id", owner.branch_id}, {"source_id", source},
                {"source_kind", meta.kind}, {"source_sha256", meta.payload_sha256}, {"original_tool", tool},
                {"workspace_sha256", durable::sha256(workspace)}};
        if (executed) {
            out.provenance["capability"] = capability;
            out.provenance["call_id"] = record.at("call_id");
        }
        return true;
    } catch (const std::exception & ex) {
        out = {};
        error = ex.what();
        return false;
    }
}

inline bool verify_fixture(const std::string & profile, const std::string & workspace,
        const server_tool_evolution::replay_fixture & fixture, std::string & error) {
    try {
        const auto & proof = fixture.provenance;
        if (proof.at("profile_id") != profile || proof.at("workspace_sha256") != durable::sha256(workspace)) {
            error = "fixture owner/workspace differs";
            return false;
        }
        server_memory_archive::archive archive;
        const server_memory_archive::identity owner{profile, proof.at("conversation_id").get<std::string>(),
                proof.at("branch_id").get<std::string>()};
        server_tool_evolution::replay_fixture actual;
        if (!read_fixture(archive, owner, workspace, proof.at("source_id").get<std::string>(), actual, error)) return false;
        if (actual.args != fixture.args || actual.expected_result != fixture.expected_result || actual.provenance != proof) {
            error = "exact archive evidence differs from the admitted fixture";
            return false;
        }
        return true;
    } catch (const std::exception & ex) {
        error = ex.what();
        return false;
    }
}

} // namespace server_tool_evolution_host
