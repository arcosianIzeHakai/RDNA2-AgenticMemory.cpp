#include "server-skills-runtime.h"
#include "server-skill-storage.h"
#include "server-skill-measurement-receipts.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>

namespace server_skills_runtime {
namespace fs = std::filesystem;
using server_workspace_index::SkillCapabilityManifest;
using server_workspace_index::SkillEntry;
using server_workspace_index::SkillRegistry;

namespace {

int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
}

bool safe_component(const std::string & name) {
    if (name.empty() || name.size() > 96 || name == "." || name == "..") return false;
    for (char c : name) {
        const bool ok = std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_' || c == '.';
        if (!ok) return false;
    }
    return true;
}

bool read_bounded(const fs::path & path, size_t max_bytes, std::string & out) {
    std::error_code ec;
    if (!fs::is_regular_file(path, ec)) return false;
    if (fs::file_size(path, ec) > max_bytes || ec) return false;
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    std::ostringstream ss;
    ss << in.rdbuf();
    out = ss.str();
    return true;
}

bool write_all(const fs::path & path, const std::string & data) {
    std::error_code ec;
    fs::create_directories(path.parent_path(), ec);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
    return static_cast<bool>(out);
}

double cosine(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.empty() || a.size() != b.size()) return 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

// Substitutes "$name" strings from `args` only. Unknown names refuse.
bool substitute_args(nlohmann::json & value, const nlohmann::json & args, std::string & error) {
    if (value.is_string()) {
        const std::string text = value.get<std::string>();
        if (text.size() > 1 && text[0] == '$') {
            const std::string key = text.substr(1);
            if (key.empty() || !args.is_object() || !args.contains(key)) {
                error = "unknown macro argument: " + text;
                return false;
            }
            value = args.at(key);
        }
        return true;
    }
    if (value.is_array()) {
        for (auto & item : value) {
            if (!substitute_args(item, args, error)) return false;
        }
        return true;
    }
    if (value.is_object()) {
        for (auto it = value.begin(); it != value.end(); ++it) {
            if (!substitute_args(it.value(), args, error)) return false;
        }
        return true;
    }
    return true;
}

} // namespace

// ---------------------------------------------------------------------------
// 1252 - embedding router.
// ---------------------------------------------------------------------------
void embedding_router::set_embedder(embedder fn) {
    std::lock_guard<std::mutex> lock(mu_);
    embedder_ = std::move(fn);
    ++embedder_generation_;
    summary_vectors_.clear(); // a different model has different vectors
}

bool embedding_router::has_embedder() const {
    std::lock_guard<std::mutex> lock(mu_);
    return static_cast<bool>(embedder_);
}

nlohmann::json embedding_router::route(const SkillRegistry & catalog,
        const std::string & query, size_t max_k, double min_cosine) {
    max_k = std::clamp<size_t>(max_k, 1, 32);
    if (!std::isfinite(min_cosine) || min_cosine < -1.0 || min_cosine > 1.0)
        return {{"error", "min_cosine must be finite and within [-1,1]"}};
    embedder embed;
    uint64_t generation;
    {
        std::lock_guard<std::mutex> lock(mu_);
        embed = embedder_;
        generation = embedder_generation_;
    }
    const auto names = catalog.list_skill_names();
    if (!embed) {
        std::vector<std::string> matched;
        for (const auto & name : catalog.match_skills_for_interaction(query, max_k)) matched.push_back(name);
        return {{"router", "keyword"}, {"matched", matched},
                {"candidates", nlohmann::json::array()}};
    }
    auto failure = [](const std::string & reason) -> nlohmann::json {
        return {{"error", reason}, {"router", "embedding"}};
    };
    auto valid_vector = [](const std::vector<float> & vector) {
        double norm = 0;
        for (float value : vector) {
            if (!std::isfinite(value)) return false;
            norm += double(value) * value;
        }
        return !vector.empty() && norm > 0 && std::isfinite(norm);
    };
    try {
        std::vector<float> query_vector;
        if (!embed(query, query_vector) || !valid_vector(query_vector))
            return failure("the embedding model failed to embed the query with a finite nonzero vector");
        struct scored { std::string name; double cosine = 0.0; };
        std::vector<scored> ranked;
        std::map<std::string, std::pair<std::string, std::vector<float>>> next_cache;
        for (const auto & name : names) {
            SkillEntry entry;
            if (!catalog.get_skill(name, entry))
                return failure("skill catalog changed during routing");
            const std::string summary_text = name + ": " + entry.summary;
            std::vector<float> summary_vector;
            {
                std::lock_guard<std::mutex> lock(mu_);
                if (generation != embedder_generation_) return failure("embedding model changed during routing");
                const auto cached = summary_vectors_.find(name);
                if (cached != summary_vectors_.end() && cached->second.first == summary_text)
                    summary_vector = cached->second.second;
            }
            // Never invoke an external model callback while holding the cache lock.
            if (summary_vector.empty() && !embed(summary_text, summary_vector))
                return failure("the embedding model failed to embed skill " + name);
            if (!valid_vector(summary_vector) || summary_vector.size() != query_vector.size())
                return failure("invalid or dimension-mismatched embedding for skill " + name);
            next_cache[name] = {summary_text, summary_vector};
            const double similarity = std::clamp(cosine(query_vector, summary_vector), -1.0, 1.0);
            if (similarity >= min_cosine) ranked.push_back({name, similarity});
        }
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (generation != embedder_generation_) return failure("embedding model changed during routing");
            summary_vectors_ = std::move(next_cache); // also prune removed catalog entries
        }
        std::sort(ranked.begin(), ranked.end(), [](const scored & a, const scored & b) {
            if (a.cosine != b.cosine) return a.cosine > b.cosine;
            return a.name < b.name;
        });
        nlohmann::json matched = nlohmann::json::array();
        nlohmann::json candidates = nlohmann::json::array();
        for (size_t i = 0; i < ranked.size() && i < max_k; ++i) matched.push_back(ranked[i].name);
        for (const auto & row : ranked) candidates.push_back({{"name", row.name}, {"cosine", row.cosine}});
        return {{"router", "embedding"}, {"matched", matched}, {"candidates", candidates}};
    } catch (...) {
        return failure("the embedding model raised an exception during routing");
    }
}

// ---------------------------------------------------------------------------
// 1253 - reviewed self-authoring.
// ---------------------------------------------------------------------------
#include "server-skill-authoring-impl.h"

// ---------------------------------------------------------------------------
// 1254 - per-skill capability manifest enforced at tool use.
// ---------------------------------------------------------------------------
bool capability_enforcer::check_tool(const SkillEntry & skill,
        const std::string & tool_name, std::string * error) {
    if (tool_name.empty()) {
        if (error) *error = "empty tool name";
        return false;
    }
    for (const auto & allowed : skill.manifest.required_tools) {
        if (allowed == tool_name) return true;
    }
    if (error) {
        *error = "capability denied: skill " + skill.name + " does not declare tool " + tool_name +
                " in its manifest required_tools";
    }
    return false;
}

void capability_enforcer::record_denial(const std::string & skill,
        const std::string & tool, const std::string & reason) const {
    std::lock_guard<std::mutex> lock(mu_);
    if (denials_by_skill_.size() > 64 && !denials_by_skill_.count(skill)) return;
    ++denials_by_skill_[skill];
    last_denial_[skill] = tool + ": " + reason;
}

nlohmann::json capability_enforcer::status() const {
    std::lock_guard<std::mutex> lock(mu_);
    nlohmann::json skills = nlohmann::json::object();
    for (const auto & kv : denials_by_skill_) {
        skills[kv.first] = {{"denials", kv.second},
                {"last", last_denial_.count(kv.first) ? nlohmann::json(last_denial_.at(kv.first)) : nlohmann::json()}};
    }
    return {{"skills", skills}};
}

// ---------------------------------------------------------------------------
// 1255 - tool-chain macros.
// ---------------------------------------------------------------------------
void macro_registry::set_limits(size_t max_steps, size_t max_macro_bytes) {
    std::lock_guard<std::mutex> lock(mu_);
    max_steps_ = std::clamp<size_t>(max_steps, 1, 256);
    max_macro_bytes_ = std::clamp<size_t>(max_macro_bytes, 256, 16 * 1024 * 1024);
}

bool macro_registry::load(const SkillRegistry & catalog, const std::string & skill,
        std::string * error) {
    SkillEntry entry;
    if (!catalog.get_skill(skill, entry)) {
        if (error) *error = "unknown skill: " + skill;
        return false;
    }
    const fs::path path = fs::path(entry.root_dir) / "macros.json";
    std::error_code ec;
    if (!fs::exists(path, ec)) {
        if (error) *error = "no macros.json in skill " + skill;
        return false;
    }
    std::string raw;
    size_t bound = 0;
    {
        std::lock_guard<std::mutex> lock(mu_);
        bound = max_macro_bytes_;
    }
    if (!read_bounded(path, bound, raw)) {
        if (error) *error = "macros.json is unreadable or exceeds its bound";
        return false;
    }
    std::map<std::string, macro_definition> parsed;
    try {
        const auto j = nlohmann::json::parse(raw);
        const auto & macros = j.at("macros");
        if (!macros.is_object()) {
            if (error) *error = "macros must be an object";
            return false;
        }
        for (auto it = macros.begin(); it != macros.end(); ++it) {
            if (!safe_component(it.key())) {
                if (error) *error = "invalid macro name: " + it.key();
                return false;
            }
            macro_definition def;
            def.skill = skill;
            def.name = it.key();
            def.description = it.value().value("description", std::string());
            if (it.value().contains("review") && it.value().at("review").is_object() &&
                    it.value().at("review").contains("candidate_sha256")) {
                def.review = it.value().at("review");
                const auto hash = def.review.value("skill_body_revision_sha256", std::string());
                if (!server_skill_storage::is_sha256(hash) ||
                        server_skill_measurement_receipts::skill_revision(entry.root_dir, false) != hash) continue;
            }
            const auto & steps = it.value().at("steps");
            if (!steps.is_array() || steps.empty()) {
                if (error) *error = "macro " + it.key() + " has no steps";
                return false;
            }
            for (const auto & step : steps) {
                macro_step s;
                s.tool = step.value("tool", std::string());
                if (s.tool.empty()) {
                    if (error) *error = "macro " + it.key() + " has an empty tool";
                    return false;
                }
                s.args = step.value("args", nlohmann::json::object());
                if (!s.args.is_object()) {
                    if (error) *error = "macro " + it.key() + " step args must be an object";
                    return false;
                }
                def.steps.push_back(std::move(s));
            }
            parsed[def.name] = std::move(def);
        }
    } catch (const std::exception & e) {
        if (error) *error = std::string("macros.json is invalid: ") + e.what();
        return false;
    }
    std::lock_guard<std::mutex> lock(mu_);
    for (auto & kv : parsed) {
        if (kv.second.steps.size() > max_steps_) {
            if (error) *error = "macro " + kv.first + " exceeds the step limit";
            return false;
        }
    }
    macros_[skill] = std::move(parsed);
    return true;
}

nlohmann::json macro_registry::run(const SkillRegistry & catalog,
        capability_enforcer & enforcer, const std::string & skill,
        const std::string & macro, const nlohmann::json & args,
        const executor & run_tool, std::string * error) {
    return run(catalog, enforcer, skill, macro, args, run_tool, error, {});
}

nlohmann::json macro_registry::run(const SkillRegistry & catalog,
        capability_enforcer & enforcer, const std::string & skill,
        const std::string & macro, const nlohmann::json & args,
        const executor & run_tool, std::string * error, const step_validator & validate) {
    return run(catalog, enforcer, skill, macro, args, run_tool, error, validate, {});
}

nlohmann::json macro_registry::run(const SkillRegistry & catalog,
        capability_enforcer & enforcer, const std::string & skill,
        const std::string & macro, const nlohmann::json & args,
        const executor & run_tool, std::string * error, const step_validator & validate,
        const review_validator & validate_review) {
    if (error) error->clear();
    const auto failure = [error](const std::string & reason) {
        if (error) *error = reason;
        return nlohmann::json{{"ok", false}, {"error", reason}, {"results", nlohmann::json::array()}};
    };
    SkillEntry entry;
    if (!catalog.get_skill(skill, entry)) {
        return failure("unknown skill: " + skill);
    }
    macro_definition def;
    {
        std::lock_guard<std::mutex> lock(mu_);
        const auto s = macros_.find(skill);
        if (s == macros_.end() || !s->second.count(macro)) {
            return failure("unknown macro: " + skill + "/" + macro);
        }
        def = s->second.at(macro);
    }
    if (!run_tool) {
        return failure("no tool executor");
    }
    if (!def.review.is_null()) {
        try {
            if (!validate_review || def.review.at("skill_body_revision_sha256") !=
                    server_skill_measurement_receipts::skill_revision(entry.root_dir, false)) {
                return failure("reviewed macro requires its current skill revision and native dispatch verification");
            }
        } catch (const std::exception & ex) {
            return failure(ex.what());
        }
    }
    // Validate the whole chain before the first side effect: a denied tool or
    // an unresolved argument stops the macro with nothing executed.
    std::vector<macro_step> resolved_steps = def.steps;
    for (size_t i = 0; i < resolved_steps.size(); ++i) {
        std::string deny;
        if (!capability_enforcer::check_tool(entry, resolved_steps[i].tool, &deny)) {
            enforcer.record_denial(skill, resolved_steps[i].tool, deny);
            if (error) *error = deny;
            return {{"ok", false}, {"error", deny}, {"step", i}, {"results", nlohmann::json::array()}};
        }
        std::string substitution_error;
        if (!substitute_args(resolved_steps[i].args, args, substitution_error)) {
            if (error) *error = substitution_error;
            return {{"ok", false}, {"error", substitution_error}, {"step", i},
                    {"results", nlohmann::json::array()}};
        }
        if (validate && !validate(resolved_steps[i].tool, resolved_steps[i].args, deny)) {
            if (deny.empty()) deny = "macro step failed validation";
            enforcer.record_denial(skill, resolved_steps[i].tool, deny);
            if (error) *error = deny;
            return {{"ok", false}, {"error", deny}, {"step", i}, {"results", nlohmann::json::array()}};
        }
    }
    if (!def.review.is_null()) {
        std::string reason;
        if (!validate_review(def.review, resolved_steps, reason)) return failure(reason.empty() ? "reviewed macro validation failed" : reason);
    }
    nlohmann::json results = nlohmann::json::array();
    for (size_t i = 0; i < resolved_steps.size(); ++i) {
        const macro_step & step = resolved_steps[i];
        nlohmann::json result;
        try {
            result = run_tool(step.tool, step.args);
        } catch (const std::exception & e) {
            result = {{"isError", true}, {"error", e.what()}};
        }
        results.push_back({{"step", i}, {"tool", step.tool}, {"result", result}});
        const bool failed = !result.is_object() ||
                (result.contains("error") && !result.at("error").is_null()) ||
                (result.contains("isError") && result.at("isError") != false) ||
                (result.contains("ok") && result.at("ok") != true);
        if (failed) {
            const std::string message = "step " + std::to_string(i) + " failed: " +
                    (result.is_object() && result.contains("error") ? result.at("error").dump() :
                            "tool returned a failure or malformed result");
            if (error) *error = message;
            return {{"ok", false}, {"error", message}, {"step", i}, {"results", results}};
        }
    }
    return {{"ok", true}, {"skill", skill}, {"macro", macro}, {"steps", def.steps.size()}, {"results", results}};
}

nlohmann::json macro_registry::list() const {
    std::lock_guard<std::mutex> lock(mu_);
    nlohmann::json out = nlohmann::json::array();
    for (const auto & skill : macros_) {
        for (const auto & macro : skill.second) {
            nlohmann::json steps = nlohmann::json::array();
            std::set<std::string> arguments;
            const auto collect_arguments = [&](const auto & self, const nlohmann::json & value) -> void {
                if (value.is_string()) {
                    const auto text = value.get<std::string>();
                    if (text.size() > 1 && text[0] == '$') arguments.insert(text.substr(1));
                } else if (value.is_structured()) {
                    for (const auto & item : value) self(self, item);
                }
            };
            for (const auto & step : macro.second.steps) {
                steps.push_back(step.tool);
                collect_arguments(collect_arguments, step.args);
            }
            out.push_back({{"skill", skill.first}, {"name", macro.first},
                    {"description", macro.second.description}, {"steps", steps}, {"arguments", arguments}});
        }
    }
    return out;
}

void macro_registry::refresh(const SkillRegistry & catalog) {
    const auto skills = catalog.list_skill_names();
    for (const auto & skill : skills) {
        if (!load(catalog, skill, nullptr)) {
            std::lock_guard<std::mutex> lock(mu_);
            macros_.erase(skill);
        }
    }
    const std::set<std::string> retained(skills.begin(), skills.end());
    std::lock_guard<std::mutex> lock(mu_);
    for (auto it = macros_.begin(); it != macros_.end();) {
        if (!retained.count(it->first)) it = macros_.erase(it);
        else ++it;
    }
}

// ---------------------------------------------------------------------------
// 1259 - ratings from measured shootouts.
// ---------------------------------------------------------------------------
namespace {
using json = nlohmann::json;
namespace durable = server_skill_storage;

void rating_require(bool ok, const char * reason) {
    if (!ok) throw std::runtime_error(reason);
}

bool exact_model(const model_identity & a, const model_identity & b) {
    return a.to_json() == b.to_json();
}

bool valid_model(const model_identity & model) {
    return !model.model_id.empty() && model.model_id.size() <= 512 &&
           durable::is_sha256(model.model_sha256) && durable::is_sha256(model.build_sha256) &&
           durable::is_sha256(model.settings_sha256);
}

bool identity_free(const shootout & row) {
    auto empty = [](const shootout_arm & arm) {
        return arm.model.model_id.empty() && arm.model.model_sha256.empty() &&
               arm.model.build_sha256.empty() && arm.model.settings_sha256.empty() && arm.receipt_sha256.empty();
    };
    return row.trial_id.empty() && row.task_sha256.empty() && empty(row.a) && empty(row.b);
}

bool valid_measured(const shootout & row) {
    return !row.trial_id.empty() && row.trial_id.size() <= 256 && durable::is_sha256(row.task_sha256) &&
           valid_model(row.a.model) && valid_model(row.b.model) && !exact_model(row.a.model, row.b.model) &&
           durable::is_sha256(row.a.receipt_sha256) && durable::is_sha256(row.b.receipt_sha256) &&
           row.a.receipt_sha256 != row.b.receipt_sha256 &&
           std::isfinite(row.a.latency_ms) && row.a.latency_ms > 0 &&
           std::isfinite(row.b.latency_ms) && row.b.latency_ms > 0;
}

json arm_json(const shootout_arm & arm) {
    return {{"label", arm.label}, {"success", arm.success}, {"latency_ms", arm.latency_ms},
            {"tokens", arm.tokens}, {"model", arm.model.to_json()}, {"receipt_sha256", arm.receipt_sha256}};
}

json row_json(const shootout & row, bool fingerprint = false) {
    return {{"skill", row.skill}, {"task", row.task}, {"a", arm_json(row.a)}, {"b", arm_json(row.b)},
            {"at_ms", fingerprint ? int64_t(0) : row.at_ms}, {"trial_id", row.trial_id},
            {"task_sha256", row.task_sha256}};
}

void exact_fields(const json & value, std::initializer_list<const char *> names) {
    rating_require(value.is_object() && value.size() == names.size(), "invalid skill rating fields");
    for (const auto name : names) rating_require(value.contains(name), "missing skill rating field");
}

model_identity model_from_json(const json & value) {
    exact_fields(value, {"model_id", "model_sha256", "build_sha256", "settings_sha256"});
    return {value.at("model_id").get<std::string>(), value.at("model_sha256").get<std::string>(),
            value.at("build_sha256").get<std::string>(), value.at("settings_sha256").get<std::string>()};
}

shootout_arm arm_from_json(const json & value) {
    exact_fields(value, {"label", "success", "latency_ms", "tokens", "model", "receipt_sha256"});
    rating_require(value.at("success").is_boolean() && value.at("latency_ms").is_number() &&
                   value.at("tokens").is_number_unsigned(), "invalid measured arm types");
    shootout_arm arm{value.at("label").get<std::string>(), value.at("success").get<bool>(),
                     value.at("latency_ms").get<double>(), value.at("tokens").get<size_t>()};
    arm.model = model_from_json(value.at("model"));
    arm.receipt_sha256 = value.at("receipt_sha256").get<std::string>();
    rating_require(std::isfinite(arm.latency_ms) && arm.latency_ms >= 0, "invalid measured latency");
    return arm;
}

shootout row_from_json(const json & value) {
    exact_fields(value, {"skill", "task", "a", "b", "at_ms", "trial_id", "task_sha256"});
    rating_require(value.at("at_ms").is_number_integer(), "invalid measured timestamp");
    shootout row{value.at("skill").get<std::string>(), value.at("task").get<std::string>(),
                 arm_from_json(value.at("a")), arm_from_json(value.at("b")), value.at("at_ms").get<int64_t>()};
    row.trial_id = value.at("trial_id").get<std::string>();
    row.task_sha256 = value.at("task_sha256").get<std::string>();
    rating_require(!row.skill.empty() && row.skill.size() <= 512 && !row.task.empty() &&
                   row.task.size() <= 4096 && !row.a.label.empty() && !row.b.label.empty() &&
                   row.at_ms >= 0 && (identity_free(row) || valid_measured(row)), "invalid skill shootout");
    return row;
}

json parse_ratings(const std::string & bytes) {
    std::vector<std::set<std::string>> keys;
    return json::parse(bytes, [&keys](int, json::parse_event_t event, json & value) {
        if (event == json::parse_event_t::object_start) keys.emplace_back();
        if (event == json::parse_event_t::key)
            rating_require(keys.back().insert(value.get<std::string>()).second, "duplicate skill rating JSON key");
        if (event == json::parse_event_t::object_end) keys.pop_back();
        return true;
    });
}

std::string task_route_key(const std::string & scope, const std::string & task_id) {
    return durable::sha256(json::array({scope, task_id}).dump());
}

json model_score(const std::string & skill, const model_identity & model,
        const std::vector<shootout> & rows, const rating_table::measurement_verifier & verifier) {
    size_t samples = 0, successes = 0;
    double latency_mean = 0.0, tokens_mean = 0.0;
    json inputs = json::array();
    if (verifier) for (const auto & row : rows) {
        if (row.skill != skill || !valid_measured(row)) continue;
        const shootout_arm * arm = exact_model(row.a.model, model) ? &row.a :
                                   exact_model(row.b.model, model) ? &row.b : nullptr;
        if (!arm) continue;
        std::string reason;
        bool verified = false;
        try { verified = verifier(row, reason); } catch (...) { verified = false; }
        if (!verified) continue;
        ++samples;
        if (arm->success) {
            ++successes;
            // Online means keep finite positive measurements finite even
            // when their raw sum would overflow. Exact inputs remain below.
            latency_mean += (arm->latency_ms - latency_mean) / double(successes);
            tokens_mean += (double(arm->tokens) - tokens_mean) / double(successes);
        }
        inputs.push_back({{"trial_id", row.trial_id}, {"task_sha256", row.task_sha256},
                          {"success", arm->success}, {"latency_ms", arm->latency_ms},
                          {"tokens", arm->tokens}, {"receipt_sha256", arm->receipt_sha256}});
    }
    rating_require(std::isfinite(latency_mean) && std::isfinite(tokens_mean), "skill measurement aggregate overflow");
    return {{"skill", skill}, {"model", model.to_json()}, {"samples", samples}, {"successes", successes},
            {"rated", samples > 0}, {"eligible", successes > 0},
            {"success_rate_lb", rating_table::wilson_lower_bound(successes, samples)},
            {"mean_latency_ms", successes ? json(latency_mean) : json(nullptr)},
            {"mean_tokens", successes ? json(tokens_mean) : json(nullptr)},
            {"receipt_provenance", verifier ? "host_verifier" : "verifier_unavailable"}, {"inputs", inputs}};
}
} // namespace

nlohmann::json model_identity::to_json() const {
    return {{"model_id", model_id}, {"model_sha256", model_sha256},
            {"build_sha256", build_sha256}, {"settings_sha256", settings_sha256}};
}

double rating_table::wilson_lower_bound(size_t wins, size_t samples, double z) {
    if (samples == 0 || wins > samples) return 0.0;
    const double n = static_cast<double>(samples);
    const double p = static_cast<double>(wins) / n;
    const double z2 = z * z;
    const double denominator = 1.0 + z2 / n;
    const double centre = p + z2 / (2.0 * n);
    const double spread = z * std::sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n);
    return std::max(0.0, (centre - spread) / denominator);
}

void rating_table::set_max_rows(size_t value) {
    std::lock_guard<std::mutex> lock(mu_);
    const size_t previous = max_rows_;
    max_rows_ = std::max<size_t>(1, value);
    auto rows = rows_;
    if (rows.size() > max_rows_) rows.erase(rows.begin(), rows.begin() + (rows.size() - max_rows_));
    std::string error;
    if (!persist_locked(rows, task_routes_, seen_trials_, &error)) {
        max_rows_ = previous;
        return;
    }
    rows_ = std::move(rows);
}

bool rating_table::record(shootout s, std::string * error) {
    if (s.skill.empty() || s.skill.size() > 512 || s.task.empty() || s.task.size() > 4096) {
        if (error) *error = "a shootout needs a skill and a bounded task";
        return false;
    }
    if (s.a.label.empty() || s.b.label.empty()) {
        if (error) *error = "both arms need a label";
        return false;
    }
    if (!std::isfinite(s.a.latency_ms) || s.a.latency_ms < 0 ||
            !std::isfinite(s.b.latency_ms) || s.b.latency_ms < 0 ||
            (!identity_free(s) && !valid_measured(s))) {
        if (error) *error = "invalid latency or incomplete model/receipt identity";
        return false;
    }
    s.at_ms = now_ms();
    std::lock_guard<std::mutex> lock(mu_);
    if (!store_healthy_) {
        if (error) *error = store_error_;
        return false;
    }
    auto seen = seen_trials_;
    if (!identity_free(s)) {
        // Authenticate before reserving the trial ID, including retries. An
        // untrusted public submission must not poison a later real receipt.
        if (!verifier_) { if (error) *error = "measured shootout requires a trusted receipt verifier"; return false; }
        try {
            std::string reason;
            if (!verifier_(s, reason)) {
                if (error) *error = reason.empty() ? "measured shootout receipt verification failed" : reason;
                return false;
            }
        } catch (const std::exception & ex) { if (error) *error = ex.what(); return false; }
        catch (...) { if (error) *error = "measured shootout receipt verifier failed"; return false; }
        std::string fingerprint;
        try { fingerprint = durable::sha256(row_json(s, true).dump()); }
        catch (const std::exception & ex) { if (error) *error = ex.what(); return false; }
        const auto prior = seen.find(s.trial_id);
        if (prior != seen.end()) {
            if (prior->second == fingerprint) return true; // idempotent retry
            if (error) *error = "trial identity already names different measured inputs";
            return false;
        }
        seen[s.trial_id] = fingerprint;
    }
    auto rows = rows_;
    rows.push_back(std::move(s));
    if (rows.size() > max_rows_) rows.erase(rows.begin(), rows.begin() + (rows.size() - max_rows_));
    if (!persist_locked(rows, task_routes_, seen, error)) return false;
    rows_ = std::move(rows);
    seen_trials_ = std::move(seen);
    return true;
}

bool rating_table::persist_locked(const std::vector<shootout> & rows,
        const std::map<std::string, json> & routes, const std::map<std::string, std::string> & seen,
        std::string * error) {
    if (!store_healthy_) { if (error) *error = store_error_; return false; }
    if (store_path_.empty()) return true;
    try {
        const fs::path path(store_path_);
        durable::writer_lock writer(path.parent_path());
        if (store_file_hash_.empty()) rating_require(!fs::exists(path), "skill ratings changed since open");
        else rating_require(durable::sha256(durable::read(path, 4 * 1024 * 1024)) == store_file_hash_,
                            "skill ratings changed since open");
        json entries = json::array();
        for (const auto & row : rows) entries.push_back(row_json(row));
        const json payload = {{"schema", 1}, {"max_rows", max_rows_}, {"rows", entries},
                              {"routes", routes}, {"seen_trials", seen}};
        const std::string bytes = json{{"payload", payload}, {"sha256", durable::sha256(payload.dump())}}.dump() + "\n";
        durable::write_atomic(path, bytes);
        rating_require(durable::read(path, 4 * 1024 * 1024) == bytes, "skill rating readback differs from committed bytes");
        store_file_hash_ = durable::sha256(bytes);
        store_error_.clear();
        return true;
    } catch (const std::exception & ex) {
        // An IO failure may have happened after rename. Require an explicit
        // verified reopen before another write; never overwrite ambiguous data.
        store_error_ = ex.what();
        store_healthy_ = false;
        if (error) *error = store_error_;
        return false;
    }
}

bool rating_table::open(const std::string & path_string, std::string * error) {
    std::lock_guard<std::mutex> lock(mu_);
    try {
        rating_require(!path_string.empty(), "empty skill rating store path");
        const auto path = fs::absolute(fs::u8path(path_string)).lexically_normal();
        durable::writer_lock writer(path.parent_path());
        std::vector<shootout> rows;
        std::map<std::string, json> routes;
        std::map<std::string, std::string> seen;
        std::string file_hash;
        size_t max_rows = max_rows_;
        if (fs::exists(path)) {
            const std::string bytes = durable::read(path, 4 * 1024 * 1024);
            const auto doc = parse_ratings(bytes);
            exact_fields(doc, {"payload", "sha256"});
            const auto & payload = doc.at("payload");
            rating_require(doc.at("sha256").is_string() && doc.at("sha256") == durable::sha256(payload.dump()),
                           "skill rating checksum mismatch");
            exact_fields(payload, {"schema", "max_rows", "rows", "routes", "seen_trials"});
            rating_require(payload.at("schema").is_number_integer() && payload.at("schema") == 1 &&
                           payload.at("max_rows").is_number_unsigned() && payload.at("max_rows").get<uint64_t>() > 0 &&
                           payload.at("max_rows").get<uint64_t>() <= uint64_t(size_t(-1)) &&
                           payload.at("rows").is_array() && payload.at("routes").is_object() &&
                           payload.at("seen_trials").is_object(), "invalid skill rating payload");
            max_rows = payload.at("max_rows").get<size_t>();
            rating_require(payload.at("rows").size() <= max_rows, "skill rating row count exceeds policy");
            for (const auto & entry : payload.at("seen_trials").items()) {
                rating_require(!entry.key().empty() && entry.key().size() <= 256 && entry.value().is_string() &&
                               durable::is_sha256(entry.value().get<std::string>()), "invalid seen trial identity");
                seen[entry.key()] = entry.value().get<std::string>();
            }
            std::set<std::string> row_ids;
            for (const auto & entry : payload.at("rows")) {
                auto row = row_from_json(entry);
                if (!identity_free(row)) {
                    rating_require(row_ids.insert(row.trial_id).second && seen.count(row.trial_id) &&
                                   seen.at(row.trial_id) == durable::sha256(row_json(row, true).dump()),
                                   "duplicate or changed measured trial");
                }
                rows.push_back(std::move(row));
            }
            for (const auto & entry : payload.at("routes").items()) {
                const auto & route = entry.value();
                exact_fields(route, {"scope", "task_id", "task_sha256", "skill", "selected", "score", "evidence", "basis_sha256"});
                const auto scope = route.at("scope").get<std::string>();
                const auto task = route.at("task_id").get<std::string>();
                rating_require(!scope.empty() && scope.size() <= 1024 && !task.empty() && task.size() <= 512 &&
                               entry.key() == task_route_key(scope, task) &&
                               durable::is_sha256(route.at("task_sha256").get<std::string>()) &&
                               !route.at("skill").get<std::string>().empty() &&
                               valid_model(model_from_json(route.at("selected"))) && route.at("score").is_object() &&
                               route.at("evidence").is_array() && !route.at("evidence").empty() &&
                               route.at("basis_sha256") == durable::sha256(route.at("evidence").dump()), "invalid sticky task route");
                for (const auto & item : route.at("evidence")) {
                    const auto row = row_from_json(item);
                    const auto selected = model_from_json(route.at("selected"));
                    rating_require(valid_measured(row) && row.skill == route.at("skill") &&
                                   (exact_model(row.a.model, selected) || exact_model(row.b.model, selected)) &&
                                   seen.count(row.trial_id) && seen.at(row.trial_id) == durable::sha256(row_json(row, true).dump()),
                                   "sticky route evidence differs from committed trial");
                }
                routes[entry.key()] = route;
            }
            file_hash = durable::sha256(bytes);
        }
        rows_ = std::move(rows);
        task_routes_ = std::move(routes);
        seen_trials_ = std::move(seen);
        max_rows_ = max_rows;
        store_path_ = path.u8string();
        store_file_hash_ = std::move(file_hash);
        store_healthy_ = true;
        store_error_.clear();
        return true;
    } catch (const std::exception & ex) {
        store_healthy_ = false;
        store_error_ = ex.what();
        if (error) *error = store_error_;
        return false;
    }
}

json rating_table::storage_status() const {
    std::lock_guard<std::mutex> lock(mu_);
    return {{"enabled", !store_path_.empty()}, {"healthy", store_healthy_}, {"error", store_error_},
            {"rows", rows_.size()}, {"seen_trials", seen_trials_.size()}, {"active_tasks", task_routes_.size()},
            {"requires_host_receipt_verifier", !bool(verifier_)}};
}

void rating_table::set_measurement_verifier(measurement_verifier verifier) {
    std::lock_guard<std::mutex> lock(mu_);
    verifier_ = std::move(verifier);
}

json rating_table::model_rating_locked(const std::string & skill, const model_identity & model) const {
    if (!store_healthy_) return {{"rated", false}, {"eligible", false}, {"error", store_error_}};
    return model_score(skill, model, rows_, verifier_);
}

json rating_table::for_model(const std::string & skill, const model_identity & model) const {
    std::lock_guard<std::mutex> lock(mu_);
    return model_rating_locked(skill, model);
}

json rating_table::select_for_task(const std::string & scope, const std::string & task_id,
        const std::string & task_sha256, const std::string & skill,
        const std::vector<model_identity> & candidates, std::string * error) {
    std::lock_guard<std::mutex> lock(mu_);
    auto fail = [&](const std::string & reason) -> json {
        if (error) *error = reason;
        return {{"ok", false}, {"error", reason}};
    };
    try {
        if (!store_healthy_) return fail(store_error_);
        if (!verifier_) return fail("host receipt verifier is unavailable");
        if (scope.empty() || scope.size() > 1024 || task_id.empty() || task_id.size() > 512 ||
                !durable::is_sha256(task_sha256) || skill.empty() || skill.size() > 512 || candidates.empty())
            return fail("invalid task scope or eligible model candidates");
        for (const auto & model : candidates) if (!valid_model(model)) return fail("invalid eligible model identity");
        const auto key = task_route_key(scope, task_id);
        const auto existing = task_routes_.find(key);
        if (existing != task_routes_.end()) {
            const auto & route = existing->second;
            if (route.at("task_sha256") != task_sha256 || route.at("skill") != skill)
                return fail("task input or skill changed; finish the prior task explicitly");
            const auto model = model_from_json(route.at("selected"));
            if (std::none_of(candidates.begin(), candidates.end(), [&](const model_identity & item) { return exact_model(item, model); }))
                return fail("selected task model identity is unavailable; no mid-task substitution");
            std::vector<shootout> evidence;
            for (const auto & item : route.at("evidence")) evidence.push_back(row_from_json(item));
            const auto checked = model_score(skill, model, evidence, verifier_);
            if (checked != route.at("score")) return fail("task measurement provenance changed; no mid-task substitution");
            return {{"ok", true}, {"model", route.at("selected")}, {"score", checked},
                    {"reused", true}, {"basis_sha256", route.at("basis_sha256")}};
        }
        json best;
        for (const auto & model : candidates) {
            const auto score = model_rating_locked(skill, model);
            if (!score.value("eligible", false)) continue;
            if (best.is_null() || score.at("success_rate_lb").get<double>() > best.at("success_rate_lb").get<double>() ||
                    (score.at("success_rate_lb") == best.at("success_rate_lb") &&
                     (score.at("mean_latency_ms").get<double>() < best.at("mean_latency_ms").get<double>() ||
                      (score.at("mean_latency_ms") == best.at("mean_latency_ms") && score.at("model").dump() < best.at("model").dump()))))
                best = score;
        }
        if (best.is_null()) return fail("no host-verified successful skill measurements for eligible models");
        const auto selected = model_from_json(best.at("model"));
        json evidence = json::array();
        for (const auto & row : rows_) if (row.skill == skill && valid_measured(row) &&
                (exact_model(row.a.model, selected) || exact_model(row.b.model, selected))) {
            std::string reason;
            bool verified = false;
            try { verified = verifier_(row, reason); } catch (...) { verified = false; }
            if (verified) evidence.push_back(row_json(row));
        }
        std::vector<shootout> checked_evidence;
        for (const auto & row : evidence) checked_evidence.push_back(row_from_json(row));
        rating_require(model_score(skill, selected, checked_evidence, verifier_) == best,
                       "measurement provenance changed during task selection");
        const auto basis = durable::sha256(evidence.dump());
        json route = {{"scope", scope}, {"task_id", task_id}, {"task_sha256", task_sha256}, {"skill", skill},
                      {"selected", best.at("model")}, {"score", best}, {"evidence", evidence}, {"basis_sha256", basis}};
        auto routes = task_routes_;
        routes[key] = std::move(route);
        if (!persist_locked(rows_, routes, seen_trials_, error)) return fail(store_error_);
        task_routes_ = std::move(routes);
        return {{"ok", true}, {"model", best.at("model")}, {"score", best}, {"reused", false}, {"basis_sha256", basis}};
    } catch (const std::exception & ex) { return fail(ex.what()); }
}

bool rating_table::finish_task(const std::string & scope, const std::string & task_id, std::string * error) {
    std::lock_guard<std::mutex> lock(mu_);
    if (scope.empty() || task_id.empty()) { if (error) *error = "missing task identity"; return false; }
    auto routes = task_routes_;
    routes.erase(task_route_key(scope, task_id));
    if (!persist_locked(rows_, routes, seen_trials_, error)) return false;
    task_routes_ = std::move(routes);
    return true;
}

nlohmann::json rating_table::for_skill(const std::string & skill) const {
    std::lock_guard<std::mutex> lock(mu_);
    return rating_locked(skill);
}

nlohmann::json rating_table::rating_locked(const std::string & skill) const {
    if (!store_healthy_) return {{"skill", skill}, {"rated", false}, {"samples", 0},
                                {"win_rate_lb", 0.0}, {"error", store_error_}};
    size_t wins = 0, losses = 0, ties = 0;
    double latency_sum = 0.0;
    size_t latency_count = 0;
    for (const auto & row : rows_) {
        if (row.skill != skill) continue;
        if (!identity_free(row)) {
            bool verified = false;
            std::string reason;
            if (verifier_) try { verified = verifier_(row, reason); } catch (...) { verified = false; }
            if (!verified) continue;
        }
        // The winner is measured, not declared: success first, then latency.
        if (row.a.success != row.b.success) {
            if (row.a.success) ++wins; else ++losses;
        } else if (row.a.success && row.b.success) {
            if (row.a.latency_ms < row.b.latency_ms) ++wins;
            else if (row.b.latency_ms < row.a.latency_ms) ++losses;
            else ++ties;
        } else {
            ++ties;
        }
        if (row.a.success && row.a.latency_ms > 0) {
            latency_sum += row.a.latency_ms;
            ++latency_count;
        }
    }
    const size_t decisive = wins + losses;
    return {
        {"skill", skill},
        {"samples", decisive},
        {"wins", wins}, {"losses", losses}, {"ties", ties},
        {"rated", decisive > 0},
        {"win_rate", decisive ? double(wins) / double(decisive) : 0.0},
        {"win_rate_lb", wilson_lower_bound(wins, decisive)},
        {"mean_latency_ms", latency_count ? latency_sum / double(latency_count) : 0.0},
    };
}

nlohmann::json rating_table::ratings() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::set<std::string> skills;
    for (const auto & row : rows_) skills.insert(row.skill);
    nlohmann::json out = nlohmann::json::array();
    for (const auto & skill : skills) out.push_back(rating_locked(skill));
    return {{"skills", out}, {"rows", rows_.size()}};
}

double rating_table::score(const std::string & skill) const {
    std::lock_guard<std::mutex> lock(mu_);
    return rating_locked(skill).value("win_rate_lb", 0.0);
}

} // namespace server_skills_runtime
