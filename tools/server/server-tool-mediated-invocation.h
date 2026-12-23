#pragma once

#include "server-tool-evolution-host.h"
#include "server-tool-plan.h"

#include <array>
#include <random>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bcrypt.h>
#endif

namespace server_tool_mediation {

using nlohmann::json;
using server_memory_archive::archive;
using server_memory_archive::identity;
namespace durable = server_tool_evolution_host::durable;

// An archive event is first-writer-wins for a dedupe key. A different random
// claim is required even for identical concurrent requests, so reading back
// the exact committed intent distinguishes the single dispatch owner.
inline std::string claim_nonce() {
    std::array<unsigned char, 32> entropy{};
#ifdef _WIN32
    if (BCryptGenRandom(nullptr, entropy.data(), static_cast<ULONG>(entropy.size()), BCRYPT_USE_SYSTEM_PREFERRED_RNG) < 0)
        throw std::runtime_error("mediated invocation entropy unavailable");
#else
    std::random_device random;
    for (auto & byte : entropy) byte = static_cast<unsigned char>(random());
#endif
    return durable::sha256(std::string(reinterpret_cast<const char *>(entropy.data()), entropy.size()));
}

enum class claim_state { absent, acquired, pending, completed, invalid };

struct observed_invocation {
    claim_state state = claim_state::absent;
    json result;
    std::string intent_source, result_source, tool, error;
    bool execution_ok = false;
};

class invocation {
public:
    invocation(identity owner, const std::string & scope_hash, const server_tool_evolution::candidate & candidate,
            const std::string & invocation_id, const json & input) : owner_(std::move(owner)) {
        if (!owner_ || invocation_id.empty() || invocation_id.size() > 256 || invocation_id.find('\0') != std::string::npos)
            throw std::invalid_argument("a bounded stable invocation_id and durable conversation identity are required");
        key_ = durable::sha256(json::array({owner_.profile_id, owner_.conversation_id, owner_.branch_id,
                scope_hash, candidate.id, invocation_id}).dump());
        request_ = durable::sha256(json::array({scope_hash, candidate.content_sha256, candidate.fixtures_sha256,
                candidate.capability, input}).dump());
        candidate_sha256_ = candidate.content_sha256;
        fixtures_sha256_ = candidate.fixtures_sha256;
        capability_ = candidate.capability;
        input_sha256_ = durable::sha256(input.dump());
    }

    observed_invocation inspect(archive & store) const {
        observed_invocation out;
        try {
            json intent;
            if (!read(store, intent_kind, intent, out.intent_source, out.error)) {
                if (!out.error.empty()) out.state = claim_state::invalid;
                return out;
            }
            if (intent.at("schema") != "mediated_invocation_intent_v1" || intent.at("request_sha256") != request_) {
                out.state = claim_state::invalid;
                out.error = "invocation_id is already bound to different reviewed input";
                return out;
            }
            if (intent.at("execution_receipt_sha256") != durable::sha256(intent.at("execution_receipt").dump()))
                throw std::runtime_error("mediated invocation execution receipt digest differs");
            const auto & proof = intent.at("execution_receipt");
            validate_proof(proof, proof.at("plan"));
            if (intent.at("plan_sha256") != proof.at("plan_sha256") || intent.at("tool") != proof.at("plan").at("tool"))
                throw std::runtime_error("mediated reservation differs from its worker plan");
            out.tool = intent.at("tool").get<std::string>();
            json completion;
            if (!read(store, result_kind, completion, out.result_source, out.error)) {
                out.state = out.error.empty() ? claim_state::pending : claim_state::invalid;
                return out;
            }
            if (completion.at("schema") != "mediated_invocation_result_v1" ||
                    completion.at("request_sha256") != request_ ||
                    completion.at("intent_sha256") != durable::sha256(intent.dump()) ||
                    completion.at("intent_source_id") != out.intent_source ||
                    completion.at("result_sha256") != durable::sha256(completion.at("result").dump())) {
                throw std::runtime_error("mediated invocation completion does not bind the reserved operation");
            }
            out.result = completion.at("result");
            out.execution_ok = completion.at("execution_ok").get<bool>();
            out.state = claim_state::completed;
        } catch (const std::exception & ex) {
            out.state = claim_state::invalid;
            out.error = ex.what();
        }
        return out;
    }

    observed_invocation reserve(archive & store, const json & plan, const json & execution_receipt) {
        auto prior = inspect(store);
        if (prior.state != claim_state::absent) return prior;
        try {
            validate_proof(execution_receipt, plan);
            const auto plan_hash = durable::sha256(plan.dump());
            intent_ = {{"schema", "mediated_invocation_intent_v1"}, {"request_sha256", request_},
                    {"nonce", claim_nonce()}, {"tool", plan.at("tool")}, {"plan_sha256", plan_hash},
                    {"execution_receipt_sha256", durable::sha256(execution_receipt.dump())},
                    {"execution_receipt", execution_receipt}};
            if (!append(store, intent_kind, "reserved", intent_, intent_source_, prior.error)) {
                prior.state = claim_state::invalid;
                return prior;
            }
            json stored;
            std::string source;
            if (!read(store, intent_kind, stored, source, prior.error) || source != intent_source_) {
                throw std::runtime_error("cannot verify the durable mediated invocation reservation: " + prior.error);
            }
            if (stored != intent_) return inspect(store); // a competing writer owns this key
            prior = inspect(store);
            if (prior.state == claim_state::pending) {
                prior.state = claim_state::acquired;
                acquired_ = true;
            }
        } catch (const std::exception & ex) {
            prior.state = claim_state::invalid;
            prior.error = ex.what();
        }
        return prior;
    }

    bool complete(archive & store, const json & result, bool ok, std::string & result_source, std::string & error) {
        if (!acquired_) { error = "mediated invocation was not reserved by this dispatcher"; return false; }
        acquired_ = false; // completion is never a reason to repeat an operation
        try {
            const json completion{{"schema", "mediated_invocation_result_v1"}, {"request_sha256", request_},
                    {"intent_sha256", durable::sha256(intent_.dump())}, {"intent_source_id", intent_source_},
                    {"result_sha256", durable::sha256(result.dump())}, {"execution_ok", ok}, {"result", result}};
            if (!append(store, result_kind, ok ? "completed" : "failed", completion, result_source, error)) return false;
            json stored;
            std::string source;
            if (!read(store, result_kind, stored, source, error) || source != result_source || stored != completion) {
                error = "mediated invocation result receipt did not round-trip exactly: " + error;
                return false;
            }
            return true;
        } catch (const std::exception & ex) { error = ex.what(); return false; }
    }

private:
    static constexpr const char * intent_kind = "runtime_mediated_invocation_intent_v1";
    static constexpr const char * result_kind = "runtime_mediated_invocation_result_v1";
    identity owner_;
    std::string key_, request_, intent_source_, candidate_sha256_, fixtures_sha256_, capability_, input_sha256_;
    json intent_;
    bool acquired_ = false;

    void validate_proof(const json & proof, const json & plan) const {
        server_tool_plan::validate(plan);
        const auto hash = durable::sha256(plan.dump());
        if (proof.at("policy") != "mediated_plan_private_json_v1" || proof.at("candidate_sha256") != candidate_sha256_ ||
                proof.at("fixtures_sha256") != fixtures_sha256_ || proof.at("capability") != capability_ ||
                proof.at("input_sha256") != input_sha256_ || proof.at("plan") != plan ||
                proof.at("plan_sha256") != hash || proof.at("result_sha256") != hash) {
            throw std::runtime_error("mediated plan lacks the bound isolated execution receipt");
        }
    }

    bool read(archive & store, const char * kind, json & out, std::string & source, std::string & error) const {
        error.clear();
        common_json value;
        if (!store.get_auxiliary_event(owner_, owner_.branch_id, kind, key_, value, source, error)) return false;
        out = server_tool_evolution_host::parse_strict(value.dump());
        return true;
    }

    bool append(archive & store, const char * kind, const char * status, const json & payload,
            std::string & source, std::string & error) const {
        return store.append_auxiliary_event(owner_, owner_.branch_id, "runtime", kind, status, key_,
                common_json::parse(payload.dump()), source, error);
    }
};

} // namespace server_tool_mediation
