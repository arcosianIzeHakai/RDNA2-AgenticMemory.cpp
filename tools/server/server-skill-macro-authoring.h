#pragma once
#include "server-skill-macro-discovery.h"
#include "server-skill-measurement-receipts.h"
#include "server-skill-storage.h"
#include "server-skills-runtime.h"
#include <algorithm>
#include <filesystem>
#include <set>
#include <sstream>
#include <stdexcept>

// Internal trusted-host adapter. A candidate locator supplied by an owner UI
// is never a pass attestation. Every derive and verifier call reloads the
// profile-visible candidate and all original native execution evidence.
namespace server_skill_macro_authoring {
struct validation_context {
    server_memory_archive::archive & archive;
    const server_workspace_index::SkillRegistry & skills;
    std::string profile_id, current_schema_sha256, workspace;
    server_skill_macro_discovery::argument_validator validate;
};
struct draft {
    std::string name, summary, instructions;
    server_workspace_index::SkillCapabilityManifest manifest;
    uint64_t version = 1;
    nlohmann::json receipt = nlohmann::json::object();
};
namespace detail {
using json = nlohmann::json;
inline constexpr const char * kind = "deterministic_macro_evidence_v1";
inline constexpr const char * marker = "<!-- deterministic_macro_evidence_v1\n";
inline void require(bool ok, const char * why) { if (!ok) throw std::runtime_error(why); }
inline json canonical(const server_skill_macro_discovery::json & value) { return json::parse(value.dump()); }
inline std::string indented(const json & value) {
    std::istringstream stream(value.dump(2)); std::string line, out;
    while (std::getline(stream, line)) out += "    " + line + "\n";
    return out;
}
inline json locator(const std::string & instructions) {
    require(instructions.size() <= 64*1024, "draft instructions exceed budget");
    const auto start = instructions.find(marker);
    require(start != std::string::npos && instructions.find(marker, start+1) == std::string::npos,
            "draft requires one structured evidence locator");
    const auto first = start + std::char_traits<char>::length(marker);
    const auto end = instructions.find("\n-->", first);
    require(end != std::string::npos && end-first <= 4096, "draft evidence locator exceeds budget");
    return json::parse(instructions.substr(first, end-first));
}
} // namespace detail

inline bool derive(const validation_context & host, const std::string & source, const std::string & expected,
        draft & out, std::string & error) {
    namespace fs = std::filesystem;
    namespace discovery = server_skill_macro_discovery;
    namespace store = server_skill_storage;
    using detail::require; using detail::json;
    out = {}; error.clear();
    try {
        require(bool(host.validate) && !host.profile_id.empty() && host.profile_id.size() <= 512 &&
                source.size() <= 512 && store::is_sha256(expected) && store::is_sha256(host.current_schema_sha256),
                "invalid trusted draft validation context");
        discovery::json original;
        if (!discovery::read_catalog_candidate(host.archive,host.profile_id,source,expected,original,error)) return false;
        require(original.dump().size() <= 1024*1024, "draft candidate exceeds evidence budget");
        const auto candidate = detail::canonical(original);
        const auto & scope = candidate.at("scope");
        require(scope.at("tool_schema_sha256") == host.current_schema_sha256, "current native schemas differ");
        const auto & steps = candidate.at("steps");
        require(steps.is_array() && steps.size() >= 2 && steps.size() <= 16 && steps.dump().size() <= 16*1024,
                "literal draft examples exceed budget");
        const auto & evidence = candidate.at("evidence");
        require(evidence.is_array() && evidence.size() >= 2 && evidence.size() <= 16 &&
                candidate.at("independent_successes") == evidence.size(), "draft requires bounded independent native chains");
        const auto workspace = fs::canonical(fs::u8path(host.workspace));
        std::set<std::string> tools;
        const std::set<std::string> native_read_only = {"read_file","grep_search","file_glob_search","get_info"};
        for (const auto & step : steps) {
            const auto tool = step.at("tool").get<std::string>();
            require(native_read_only.count(tool) != 0, "draft tool is not an eligible native read-only tool");
            tools.insert(tool);
        }
        server_workspace_index::SkillEntry installed, current;
        require(host.skills.get_skill(scope.at("skill").get<std::string>(), installed), "source skill is not installed");
        const auto revision = server_skill_measurement_receipts::skill_revision(installed.root_dir);
        require(revision == scope.at("skill_revision_sha256"), "source skill revision changed since discovery");
        server_workspace_index::SkillRegistry current_catalog;
        require(current_catalog.register_skill_dir(installed.root_dir,&error) &&
                current_catalog.get_skill(installed.name,current), "current source skill cannot be loaded");
        const std::set<std::string> allowed(current.manifest.required_tools.begin(),current.manifest.required_tools.end());
        require(allowed == scope.at("allowed_tools").get<std::set<std::string>>() &&
                std::includes(allowed.begin(),allowed.end(),tools.begin(),tools.end()), "source skill manifest changed");
        const auto body_revision = server_skill_measurement_receipts::skill_revision(installed.root_dir,false);
        std::vector<discovery::trajectory_reference> refs;
        for (const auto & chain : evidence) {
            require(chain.at("profile_id") == host.profile_id, "draft evidence belongs to another profile");
            const auto & executions = chain.at("verified_chain").at("execution_refs");
            require(executions.size() == steps.size(), "draft evidence does not cover every literal step");
            for (const auto & execution : executions) {
                require(!execution.at("native_observation_source_id").get<std::string>().empty() &&
                        store::is_sha256(execution.at("native_observation_sha256").get<std::string>()),
                        "draft requires original native observation evidence");
                std::error_code ec;
                require(fs::equivalent(workspace,fs::u8path(execution.at("workspace_root").get<std::string>()),ec) && !ec,
                        "draft evidence workspace differs");
                const auto target = fs::weakly_canonical(fs::u8path(execution.at("canonical_path").get<std::string>()));
                const auto relative = target.lexically_relative(workspace);
                require(!relative.empty() && !relative.is_absolute() && *relative.begin() != "..",
                        "draft evidence target escapes workspace");
            }
            refs.push_back({{host.profile_id,chain.at("conversation_id").get<std::string>(),
                    chain.at("branch_id").get<std::string>()},chain.at("trajectory_source_id").get<std::string>()});
        }
        discovery::scope scoped{current.name,revision,host.current_schema_sha256,allowed};
        std::vector<discovery::json> verified;
        if (!discovery::discover_across_conversations(host.archive,host.profile_id,scoped,refs,host.validate,verified,error)) return false;
        require(std::any_of(verified.begin(),verified.end(),[&](const discovery::json & value) {
            return discovery::candidate_digest(value) == expected && detail::canonical(value) == candidate;
        }), "original native draft evidence did not reconstruct exactly");
        require(server_skill_measurement_receipts::skill_revision(installed.root_dir) == revision,
                "source skill changed during draft validation");
        const json locator{{"kind",detail::kind},{"profile_id",host.profile_id},{"candidate_source_id",source},
                {"candidate_sha256",expected},{"source_skill",current.name},{"source_skill_revision_sha256",revision},
                {"source_skill_body_revision_sha256",body_revision},{"tool_schema_sha256",host.current_schema_sha256},
                {"workspace_root",workspace.u8string()}};
        draft value;
        value.name = "native-chain-" + expected;
        value.summary = "Reproduce an owner-reviewed chain of verified native reads";
        value.manifest.required_tools.assign(tools.begin(),tools.end());
        // There are no generated resources or scripts. Empty allowed_paths
        // grants no skill-resource access; native calls retain exact literals
        // and still pass the current scoped dispatcher on every execution.
        value.manifest.allowed_paths.clear();
        value.manifest.allow_network = false; value.manifest.allow_script_exec = false;
        value.instructions = "---\nname: " + value.name + "\ndescription: " + value.summary + "\n---\n"
            "# Verified native read procedure\n\n"
            "This deterministic draft records a literal procedure supported by independently verified native executions. "
            "It requires explicit owner review before publication. The receipt validates archived evidence and draft identity; "
            "it does not claim model quality, generalization, inference testing or successful execution on new inputs.\n\n"
            "Evidence locator:\n" + detail::marker + locator.dump() + "\n-->\n\n"
            "Use only the exact ordered literal calls below in the recorded profile and workspace. "
            "Do not substitute arguments or expand permissions. Revalidate current native schemas and the source skill policy "
            "before using this procedure. Stop if any call fails or the evidence no longer validates. "
            "This skill grants no network, script or skill-resource access.\n\nLiteral invocation examples:\n\n" + detail::indented(steps);
        require(value.instructions.size() <= 32*1024, "generated draft exceeds instruction budget");
        const auto evidence_sha = store::sha256(candidate.dump());
        const json checks{{"kind",detail::kind},{"producer_version",value.version},{"locator",locator},
                {"evidence_sha256",evidence_sha},{"checks",{"profile_visible_candidate","two_independent_native_chains",
                "full_original_execution_evidence","exact_current_skill_revision_manifest_schema_workspace",
                "bounded_literal_native_examples","least_privilege_manifest","exact_draft_reconstruction"}}};
        value.receipt = {{"passed",true},{"version",value.version},
                {"content_sha256",server_skills_runtime::authoring_queue::content_hash(value.name,value.summary,value.instructions,value.manifest,value.version)},
                {"test_sha256",store::sha256(checks.dump())},{"evidence_sha256",evidence_sha}};
        out = std::move(value); return true;
    } catch (const std::exception & ex) { error = ex.what(); return false; }
}

inline bool verify(const validation_context & host, const server_skills_runtime::proposal & proposed, std::string & error) {
    error.clear();
    try {
        const auto locator = detail::locator(proposed.instructions);
        detail::require(locator.at("kind") == detail::kind && locator.at("profile_id") == host.profile_id,
                "automatic draft locator belongs to another producer or profile");
        draft exact;
        if (!derive(host,locator.at("candidate_source_id").get<std::string>(),locator.at("candidate_sha256").get<std::string>(),exact,error)) return false;
        detail::require(proposed.automatic && proposed.version == exact.version && proposed.name == exact.name &&
                proposed.summary == exact.summary && proposed.instructions == exact.instructions &&
                proposed.content_sha256 == exact.receipt.at("content_sha256") && proposed.test_receipt == exact.receipt &&
                server_skills_runtime::authoring_queue::content_hash(proposed.name,proposed.summary,proposed.instructions,
                        proposed.manifest,proposed.version) == exact.receipt.at("content_sha256"),
                "automatic draft differs from exact verified reconstruction");
        return true;
    } catch (const std::exception & ex) { error = ex.what(); return false; }
}

// The host must install a queue verifier that calls verify with its current
// authenticated profile/schema/workspace context, keeping dependencies alive.
// This adapter never installs a permissive verifier or publishes automatically.
inline bool stage(const validation_context & host, server_skills_runtime::authoring_queue & queue,
        const std::string & source, const std::string & expected, std::string & id, std::string & error) {
    id.clear(); draft value;
    if (!derive(host,source,expected,value,error)) return false;
    const auto existing = queue.list();
    if (existing.value("read_only",true)) { error = existing.value("error",std::string("authoring queue is read-only")); return false; }
    for (const auto & row : existing.at("proposals")) {
        if (row.value("automatic",false) && row.at("name") == value.name &&
                row.at("content_sha256") == value.receipt.at("content_sha256")) {
            id = row.at("id").get<std::string>(); return true;
        }
    }
    return queue.propose_automatic(value.name,value.summary,value.instructions,value.manifest,value.version,value.receipt,&id,&error);
}
} // namespace server_skill_macro_authoring
