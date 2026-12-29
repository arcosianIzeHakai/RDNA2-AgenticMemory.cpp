#include "server-argus.h"
#include "server-skill-storage.h"

#include "hash/hash.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>

namespace server_argus {

namespace {

constexpr size_t kMaxSteerTextBytes = 16384;
constexpr size_t kMaxSteerQueueDepth = 64;
constexpr size_t kMaxSteerAppliedHistory = 128;
std::atomic<uint64_t> g_argus_steer_serial{0};

int64_t now_unix_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
}

std::string sha256_hex(const std::string & data) {
    return hash_sha256_hex(data.data(), data.size());
}

std::string lower_ascii(std::string value) {
    for (char & c : value) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return value;
}

std::string clip(const std::string & value, size_t max_bytes) {
    if (value.size() <= max_bytes) return value;
    std::string out = value.substr(0, max_bytes);
    while (!out.empty() && (static_cast<unsigned char>(out.back()) & 0xC0) == 0x80) out.pop_back();
    if (!out.empty() && (static_cast<unsigned char>(out.back()) & 0x80) != 0) out.pop_back();
    return out;
}

std::string trim_ascii(const std::string & value) {
    size_t begin = 0;
    size_t end = value.size();
    while (begin < end && std::isspace(static_cast<unsigned char>(value[begin]))) ++begin;
    while (end > begin && std::isspace(static_cast<unsigned char>(value[end - 1]))) --end;
    return value.substr(begin, end - begin);
}

nlohmann::json step_to_json(const step_record & value) {
    return {
        {"index", value.index},
        {"actor", role_name(value.actor)},
        {"action", value.action},
        {"tool", value.tool},
        {"output", value.output},
        {"tokens", value.tokens},
        {"at_unix_ms", value.at_unix_ms},
        {"input", value.input},
        {"model", value.model},
        {"government_id", value.government_id},
        {"government_name", value.government_name},
        {"ok", value.ok},
        {"error", value.error},
        {"vision_capable", value.vision_capable},
    };
}

step_record step_from_json(const nlohmann::json & value) {
    step_record out;
    out.index      = value.value("index", 0);
    if (!parse_role(value.value("actor", std::string("engineer")), out.actor)) out.actor = role::engineer;
    out.action     = value.value("action", std::string());
    out.tool       = value.value("tool", std::string());
    out.output     = value.value("output", std::string());
    out.tokens     = value.value("tokens", int64_t(0));
    out.at_unix_ms = value.value("at_unix_ms", int64_t(0));
    out.input      = value.value("input", std::string());
    out.model      = value.value("model", std::string());
    out.government_id   = value.value("government_id", std::string());
    out.government_name = value.value("government_name", std::string());
    out.ok         = value.value("ok", true);
    out.error      = value.value("error", std::string());
    out.vision_capable = value.value("vision_capable", false);
    return out;
}

nlohmann::json review_to_json(const review_record & value) {
    return {
        {"deterministic_ok", value.deterministic_ok},
        {"verification_ok", value.verification_ok},
        {"approved", value.approved},
        {"model_verdict", value.model_verdict},
        {"checks", value.checks},
        {"reason", value.reason},
    };
}

review_record review_from_json(const nlohmann::json & value) {
    review_record out;
    if (!value.is_object()) return out;
    out.deterministic_ok = value.value("deterministic_ok", false);
    out.verification_ok  = value.value("verification_ok", false);
    out.approved         = value.value("approved", false);
    out.model_verdict    = value.value("model_verdict", std::string());
    out.reason           = value.value("reason", std::string());
    if (value.contains("checks") && value.at("checks").is_array()) {
        for (const auto & entry : value.at("checks")) {
            if (entry.is_string()) out.checks.push_back(entry.get<std::string>());
        }
    }
    return out;
}

nlohmann::json steer_note_to_json(const steer_note & n) {
    return {
        {"note_id", n.note_id},
        {"mission_id", n.mission_id},
        {"target", n.target},
        {"text", n.text},
        {"source", n.source},
        {"queued_unix_ms", n.queued_unix_ms},
        {"applied_unix_ms", n.applied_unix_ms},
        {"applied_at_step", n.applied_at_step},
        {"applied", n.applied},
    };
}

steer_note steer_note_from_json(const nlohmann::json & j, const std::string & mission_id, bool default_applied) {
    steer_note n;
    if (!j.is_object()) return n;
    n.note_id = j.contains("note_id") && j.at("note_id").is_string() ? j.at("note_id").get<std::string>() : std::string();
    n.mission_id = j.contains("mission_id") && j.at("mission_id").is_string() ? j.at("mission_id").get<std::string>() : mission_id;
    n.target = j.contains("target") && j.at("target").is_string() ? j.at("target").get<std::string>() : std::string("argus");
    n.text = j.contains("text") && j.at("text").is_string() ? j.at("text").get<std::string>() : std::string();
    const std::string src = j.contains("source") && j.at("source").is_string() ? j.at("source").get<std::string>() : std::string("voice");
    n.source = (src == "text") ? "text" : "voice";
    n.queued_unix_ms = j.contains("queued_unix_ms") && j.at("queued_unix_ms").is_number_integer() ? j.at("queued_unix_ms").get<int64_t>() : int64_t(0);
    n.applied_unix_ms = j.contains("applied_unix_ms") && j.at("applied_unix_ms").is_number_integer() ? j.at("applied_unix_ms").get<int64_t>() : int64_t(0);
    n.applied_at_step = j.contains("applied_at_step") && j.at("applied_at_step").is_number_integer() ? j.at("applied_at_step").get<int>() : -1;
    n.applied = j.contains("applied") && j.at("applied").is_boolean() ? j.at("applied").get<bool>() : default_applied;
    return n;
}

mission mission_from_json(const nlohmann::json & value) {
    mission out;
    out.id   = value.at("id").get<std::string>();
    out.goal = value.value("goal", std::string());
    out.round_table = value.value("round_table", nlohmann::json::object());
    const std::string state = value.value("state", std::string("planned"));
    if (state == "running") out.state = mission_state::running;
    else if (state == "reviewing") out.state = mission_state::reviewing;
    else if (state == "completed") out.state = mission_state::completed;
    else if (state == "rejected") out.state = mission_state::rejected;
    else if (state == "aborted") out.state = mission_state::aborted;
    else if (state == "bounded") out.state = mission_state::bounded;
    else out.state = mission_state::planned;
    std::string budgets_error;
    budgets_from_json(value.value("budgets", nlohmann::json::object()), out.bounds, budgets_error);
    if (value.contains("steps") && value.at("steps").is_array()) {
        for (const auto & step : value.at("steps")) out.steps.push_back(step_from_json(step));
    }
    if (value.contains("proposal_ids") && value.at("proposal_ids").is_array()) {
        for (const auto & id : value.at("proposal_ids")) {
            if (id.is_string()) out.proposal_ids.push_back(id.get<std::string>());
        }
    }
    out.tokens_used      = value.value("tokens_used", int64_t(0));
    out.created_unix_ms  = value.value("created_unix_ms", int64_t(0));
    out.started_unix_ms  = value.value("started_unix_ms", int64_t(0));
    out.finished_unix_ms = value.value("finished_unix_ms", int64_t(0));
    out.stop_reason      = value.value("stop_reason", std::string());
    out.run_id           = value.value("run_id", std::string());
    out.parent_id        = value.value("parent_id", std::string());
    out.root_id          = value.value("root_id", std::string());
    out.depth            = std::max(0, value.value("depth", 0));
    std::string tree_error;
    tree_budgets_from_json(value.value("tree", nlohmann::json::object()), out.tree, tree_error);
    out.returned         = value.value("returned", false);
    out.promoted         = value.value("promoted", false);
    out.return_reason    = value.value("return_reason", std::string());
    out.promotion_summary = value.value("promotion_summary", std::string());
    out.returned_unix_ms = value.value("returned_unix_ms", int64_t(0));
    out.promoted_unix_ms = value.value("promoted_unix_ms", int64_t(0));
    if (value.contains("steering_queue") && value.at("steering_queue").is_array()) {
        for (const auto & entry : value.at("steering_queue")) {
            if (!entry.is_object()) continue;
            if (out.steering_queue.size() >= kMaxSteerQueueDepth) break;
            out.steering_queue.push_back(steer_note_from_json(entry, out.id, false));
        }
    }
    if (value.contains("steering_applied") && value.at("steering_applied").is_array()) {
        for (const auto & entry : value.at("steering_applied")) {
            if (!entry.is_object()) continue;
            out.steering_applied.push_back(steer_note_from_json(entry, out.id, true));
        }
        if (out.steering_applied.size() > kMaxSteerAppliedHistory) {
            out.steering_applied.erase(out.steering_applied.begin(),
                out.steering_applied.begin() + static_cast<std::ptrdiff_t>(out.steering_applied.size() - kMaxSteerAppliedHistory));
        }
    }
    // A root always names itself; an old snapshot without the field is a root.
    if (out.parent_id.empty()) {
        out.root_id = out.id;
        out.depth = 0;
    } else if (out.root_id.empty()) {
        out.root_id = out.parent_id;
    }
    return out;
}

proposal proposal_from_json(const nlohmann::json & value) {
    proposal out;
    out.id          = value.at("id").get<std::string>();
    out.mission_id  = value.value("mission_id", std::string());
    parse_proposal_kind(value.value("kind", std::string("memory")), out.kind);
    if (!parse_role(value.value("author", std::string("planner")), out.author)) out.author = role::planner;
    out.name        = value.value("name", std::string());
    out.content     = value.value("content", nlohmann::json::object());
    out.evidence    = value.value("evidence", nlohmann::json::object());
    out.content_sha256 = value.value("content_sha256", std::string());
    const std::string state = value.value("state", std::string("staged"));
    if (state == "reviewing") out.state = proposal_state::reviewing;
    else if (state == "approved") out.state = proposal_state::approved;
    else if (state == "admitted") out.state = proposal_state::admitted;
    else if (state == "rejected") out.state = proposal_state::rejected;
    else out.state = proposal_state::staged;
    out.review              = review_from_json(value.value("review", nlohmann::json::object()));
    out.verified            = value.value("verified", false);
    out.verification_detail = value.value("verification_detail", std::string());
    out.decision_reason     = value.value("decision_reason", std::string());
    out.created_unix_ms     = value.value("created_unix_ms", int64_t(0));
    out.decided_unix_ms     = value.value("decided_unix_ms", int64_t(0));
    return out;
}

artifact artifact_from_json(const nlohmann::json & value) {
    artifact out;
    out.id   = value.at("id").get<std::string>();
    out.proposal_id = value.value("proposal_id", std::string());
    out.mission_id  = value.value("mission_id", std::string());
    parse_proposal_kind(value.value("kind", std::string("memory")), out.kind);
    out.name        = value.value("name", std::string());
    out.content     = value.value("content", nlohmann::json::object());
    out.evidence    = value.value("evidence", nlohmann::json::object());
    out.content_sha256 = value.value("content_sha256", std::string());
    out.admitted_unix_ms = value.value("admitted_unix_ms", int64_t(0));
    return out;
}

nlohmann::json record_to_json(const journal_record & value) {
    return {
        {"seq", value.seq},
        {"at_unix_ms", value.at_unix_ms},
        {"type", value.type},
        {"mission_id", value.mission_id},
        {"role", value.role},
        {"payload", value.payload},
        {"prev_hash", value.prev_hash},
        {"hash", value.hash},
    };
}

journal_record record_from_json(const nlohmann::json & value) {
    journal_record out;
    out.seq        = value.at("seq").get<uint64_t>();
    out.at_unix_ms = value.value("at_unix_ms", int64_t(0));
    out.type       = value.at("type").get<std::string>();
    out.mission_id = value.value("mission_id", std::string());
    out.role       = value.value("role", std::string());
    out.payload    = value.value("payload", nlohmann::json::object());
    out.prev_hash  = value.value("prev_hash", std::string());
    out.hash       = value.at("hash").get<std::string>();
    return out;
}

std::string record_hash(const journal_record & value) {
    return sha256_hex(std::to_string(value.seq) + "|" + value.type + "|" + value.mission_id + "|" +
            value.role + "|" + std::to_string(value.at_unix_ms) + "|" + value.prev_hash + "|" +
            value.payload.dump());
}

std::string read_text_file(const std::filesystem::path & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return std::string();
    std::ostringstream buffer;
    buffer << in.rdbuf();
    return buffer.str();
}

} // namespace

// ---------------------------------------------------------------------------
// Names and capability table
// ---------------------------------------------------------------------------

const char * role_name(role value) {
    switch (value) {
        case role::manager:  return "manager";
        case role::planner:  return "planner";
        case role::engineer: return "engineer";
        case role::reviewer: return "reviewer";
    }
    return "unknown";
}

bool parse_role(const std::string & text, role & out) {
    if (text == "manager")  { out = role::manager;  return true; }
    if (text == "planner")  { out = role::planner;  return true; }
    if (text == "engineer") { out = role::engineer; return true; }
    if (text == "reviewer") { out = role::reviewer; return true; }
    return false;
}

capability check_capability(role actor, const std::string & action) {
    // Read-only registry/run views are open to every role; mutations below are
    // single-owner.
    if (action == "government.list" || action == "government.get" ||
            action == "run.status" || action == "run.list") {
        capability out;
        out.allowed = true;
        return out;
    }
    struct rule {
        const char * action;
        role owner;
    };
    static const rule rules[] = {
        {"mission.start",   role::manager},
        {"mission.spawn",   role::manager},
        {"mission.promote", role::manager},
        {"mission.step",    role::engineer},
        {"mission.propose", role::planner},
        {"proposal.review", role::reviewer},
        {"proposal.admit",  role::manager},
        {"proposal.reject", role::manager},
        {"mission.abort",   role::manager},
        {"government.create", role::manager},
        {"government.update", role::manager},
        {"government.delete", role::manager},
        {"government.clone",  role::manager},
        {"run.start",         role::manager},
        {"run.abort",         role::manager},
    };
    for (const auto & entry : rules) {
        if (action != entry.action) continue;
        capability out;
        out.allowed = actor == entry.owner;
        if (!out.allowed) {
            out.reason = std::string("role ") + role_name(actor) + " cannot perform " + action +
                    "; only " + role_name(entry.owner) + " may";
        }
        return out;
    }
    capability out;
    out.reason = "unknown argus action: " + action;
    return out;
}

const char * mission_state_name(mission_state value) {
    switch (value) {
        case mission_state::planned:   return "planned";
        case mission_state::running:   return "running";
        case mission_state::reviewing: return "reviewing";
        case mission_state::completed: return "completed";
        case mission_state::rejected:  return "rejected";
        case mission_state::aborted:   return "aborted";
        case mission_state::bounded:   return "bounded";
    }
    return "unknown";
}

bool mission_state_terminal(mission_state value) {
    return value == mission_state::completed || value == mission_state::rejected ||
           value == mission_state::aborted || value == mission_state::bounded;
}

const char * proposal_kind_name(proposal_kind value) {
    switch (value) {
        case proposal_kind::memory:    return "memory";
        case proposal_kind::skill:     return "skill";
        case proposal_kind::procedure: return "procedure";
    }
    return "unknown";
}

bool parse_proposal_kind(const std::string & text, proposal_kind & out) {
    if (text == "memory")    { out = proposal_kind::memory;    return true; }
    if (text == "skill")     { out = proposal_kind::skill;     return true; }
    if (text == "procedure") { out = proposal_kind::procedure; return true; }
    return false;
}

const char * proposal_state_name(proposal_state value) {
    switch (value) {
        case proposal_state::staged:    return "staged";
        case proposal_state::reviewing: return "reviewing";
        case proposal_state::approved:  return "approved";
        case proposal_state::admitted:  return "admitted";
        case proposal_state::rejected:  return "rejected";
    }
    return "unknown";
}

// ---------------------------------------------------------------------------
// Budgets
// ---------------------------------------------------------------------------

bool budgets::tool_allowed(const std::string & tool) const {
    return std::find(allowed_tools.begin(), allowed_tools.end(), tool) != allowed_tools.end();
}

nlohmann::json budgets_to_json(const budgets & value) {
    return {
        {"max_steps", value.max_steps},
        {"max_wall_ms", value.max_wall_ms},
        {"max_tokens", value.max_tokens},
        {"allowed_tools", value.allowed_tools},
    };
}

// Caps treat 0 as unlimited; narrowing keeps the stricter finite cap.
static int64_t narrower_cap(int64_t a, int64_t b) {
    if (a <= 0) return b;
    if (b <= 0) return a;
    return std::min(a, b);
}
static int narrower_cap_int(int a, int b) {
    return static_cast<int>(narrower_cap(a, b));
}

bool budgets_from_json(const nlohmann::json & value, budgets & out, std::string & error) {
    if (!value.is_object()) {
        error = "budgets must be an object";
        return false;
    }
    static const char * allowed[] = {"max_steps", "max_wall_ms", "max_tokens", "allowed_tools"};
    for (auto it = value.begin(); it != value.end(); ++it) {
        if (std::find_if(std::begin(allowed), std::end(allowed),
                [&](const char * key) { return it.key() == key; }) == std::end(allowed)) {
            error = "unknown budgets field: " + it.key();
            return false;
        }
    }
    budgets parsed = out;
    if (value.contains("max_steps")) {
        if (!value.at("max_steps").is_number_integer()) { error = "max_steps must be an integer"; return false; }
        parsed.max_steps = value.at("max_steps").get<int>();
    }
    if (value.contains("max_wall_ms")) {
        if (!value.at("max_wall_ms").is_number_integer()) { error = "max_wall_ms must be an integer"; return false; }
        parsed.max_wall_ms = value.at("max_wall_ms").get<int64_t>();
    }
    if (value.contains("max_tokens")) {
        if (!value.at("max_tokens").is_number_integer()) { error = "max_tokens must be an integer"; return false; }
        parsed.max_tokens = value.at("max_tokens").get<int64_t>();
    }
    if (value.contains("allowed_tools")) {
        if (!value.at("allowed_tools").is_array()) { error = "allowed_tools must be an array"; return false; }
        parsed.allowed_tools.clear();
        for (const auto & entry : value.at("allowed_tools")) {
            if (!entry.is_string()) { error = "allowed_tools entries must be strings"; return false; }
            const std::string tool = entry.get<std::string>();
            if (tool.empty() || tool.size() > 128) { error = "allowed_tools entries are bounded to 128 bytes"; return false; }
            parsed.allowed_tools.push_back(tool);
        }
    }
    if (parsed.max_steps < 0) { error = "max_steps must be nonnegative (0 = unlimited)"; return false; }
    if (parsed.max_wall_ms < 0) { error = "max_wall_ms must be nonnegative (0 = unlimited)"; return false; }
    if (parsed.max_tokens < 0) { error = "max_tokens must be nonnegative (0 = unlimited)"; return false; }
    // allowed_tools has no invented entry ceiling: the mission's own list is
    // bounded only by what the caller supplies.
    out = parsed;
    return true;
}

nlohmann::json tree_budgets_to_json(const tree_budgets & value) {
    return {
        {"max_depth", value.max_depth},
        {"max_missions", value.max_missions},
        {"max_total_steps", value.max_total_steps},
        {"max_total_tokens", value.max_total_tokens},
        {"max_total_wall_ms", value.max_total_wall_ms},
    };
}

bool tree_budgets_from_json(const nlohmann::json & value, tree_budgets & out, std::string & error) {
    if (value.is_null()) return true; // absent tree budget keeps the default
    if (!value.is_object()) {
        error = "tree budgets must be an object";
        return false;
    }
    static const char * allowed[] = {"max_depth", "max_missions", "max_total_steps",
            "max_total_tokens", "max_total_wall_ms"};
    for (auto it = value.begin(); it != value.end(); ++it) {
        if (std::find_if(std::begin(allowed), std::end(allowed),
                [&](const char * key) { return it.key() == key; }) == std::end(allowed)) {
            error = "unknown tree budgets field: " + it.key();
            return false;
        }
    }
    tree_budgets parsed = out;
    if (value.contains("max_depth")) {
        if (!value.at("max_depth").is_number_integer()) { error = "max_depth must be an integer"; return false; }
        parsed.max_depth = value.at("max_depth").get<int>();
    }
    if (value.contains("max_missions")) {
        if (!value.at("max_missions").is_number_integer()) { error = "max_missions must be an integer"; return false; }
        parsed.max_missions = value.at("max_missions").get<int>();
    }
    if (value.contains("max_total_steps")) {
        if (!value.at("max_total_steps").is_number_integer()) { error = "max_total_steps must be an integer"; return false; }
        parsed.max_total_steps = value.at("max_total_steps").get<int64_t>();
    }
    if (value.contains("max_total_tokens")) {
        if (!value.at("max_total_tokens").is_number_integer()) { error = "max_total_tokens must be an integer"; return false; }
        parsed.max_total_tokens = value.at("max_total_tokens").get<int64_t>();
    }
    if (value.contains("max_total_wall_ms")) {
        if (!value.at("max_total_wall_ms").is_number_integer()) { error = "max_total_wall_ms must be an integer"; return false; }
        parsed.max_total_wall_ms = value.at("max_total_wall_ms").get<int64_t>();
    }
    if (parsed.max_depth < 1) { error = "max_depth must be positive"; return false; }
    // The depth ceiling is a safety invariant, not a taste limit: a value
    // above it is clamped so recursion can never be unbounded.
    parsed.max_depth = std::min(parsed.max_depth, max_supported_mission_depth);
    if (parsed.max_missions < 1) { error = "max_missions must be positive"; return false; }
    if (parsed.max_total_steps < 0) { error = "max_total_steps must be nonnegative (0 = unlimited)"; return false; }
    if (parsed.max_total_tokens < 0) { error = "max_total_tokens must be nonnegative (0 = unlimited)"; return false; }
    if (parsed.max_total_wall_ms < 0) { error = "max_total_wall_ms must be nonnegative (0 = unlimited)"; return false; }
    out = parsed;
    return true;
}

std::string normalize_goal(const std::string & goal) {
    std::string out;
    out.reserve(goal.size());
    bool pending_space = false;
    for (const char c : goal) {
        const unsigned char u = static_cast<unsigned char>(c);
        if (std::isspace(u)) {
            pending_space = !out.empty();
            continue;
        }
        if (pending_space) {
            out.push_back(' ');
            pending_space = false;
        }
        out.push_back(static_cast<char>(std::tolower(u)));
    }
    return out;
}

// ---------------------------------------------------------------------------
// JSON views
// ---------------------------------------------------------------------------

nlohmann::json mission_to_json(const mission & value) {
    nlohmann::json steps = nlohmann::json::array();
    for (const auto & step : value.steps) steps.push_back(step_to_json(step));
    nlohmann::json steering_queue = nlohmann::json::array();
    for (const auto & note : value.steering_queue) steering_queue.push_back(steer_note_to_json(note));
    nlohmann::json steering_applied = nlohmann::json::array();
    for (const auto & note : value.steering_applied) steering_applied.push_back(steer_note_to_json(note));
    // Additive per-member token accounting: round-table member records carry a
    // usage object; surface the same total (total_tokens, else completion_tokens)
    // the mission transcript reports, as a plain tokens field for clients.
    nlohmann::json round_table = value.round_table;
    if (round_table.is_object() && round_table.contains("members") && round_table.at("members").is_array()) {
        for (auto & member : round_table.at("members")) {
            if (!member.is_object() || member.contains("tokens")) continue;
            const auto usage = member.value("usage", nlohmann::json::object());
            int64_t tokens = 0;
            if (usage.is_object()) {
                for (const char * key : {"total_tokens", "completion_tokens"}) {
                    if (usage.contains(key) && usage.at(key).is_number_integer()) {
                        tokens = usage.at(key).get<int64_t>();
                        break;
                    }
                }
            }
            member["tokens"] = tokens;
        }
    }
    return {
        {"id", value.id},
        {"goal", value.goal},
        {"state", mission_state_name(value.state)},
        {"budgets", budgets_to_json(value.bounds)},
        {"steps", steps},
        {"proposal_ids", value.proposal_ids},
        {"tokens_used", value.tokens_used},
        {"created_unix_ms", value.created_unix_ms},
        {"started_unix_ms", value.started_unix_ms},
        {"finished_unix_ms", value.finished_unix_ms},
        {"stop_reason", value.stop_reason},
        {"run_id", value.run_id},
        {"parent_id", value.parent_id},
        {"root_id", value.root_id},
        {"round_table", round_table},
        {"depth", value.depth},
        {"tree", tree_budgets_to_json(value.tree)},
        {"returned", value.returned},
        {"promoted", value.promoted},
        {"return_reason", value.return_reason},
        {"promotion_summary", value.promotion_summary},
        {"returned_unix_ms", value.returned_unix_ms},
        {"promoted_unix_ms", value.promoted_unix_ms},
        {"steering_queue", steering_queue},
        {"steering_applied", steering_applied},
    };
}

nlohmann::json proposal_to_json(const proposal & value, bool include_content) {
    nlohmann::json out = {
        {"id", value.id},
        {"mission_id", value.mission_id},
        {"kind", proposal_kind_name(value.kind)},
        {"author", role_name(value.author)},
        {"name", value.name},
        {"content_sha256", value.content_sha256},
        {"state", proposal_state_name(value.state)},
        {"review", review_to_json(value.review)},
        {"verified", value.verified},
        {"verification_detail", value.verification_detail},
        {"decision_reason", value.decision_reason},
        {"created_unix_ms", value.created_unix_ms},
        {"decided_unix_ms", value.decided_unix_ms},
    };
    if (include_content) {
        out["content"] = value.content;
        out["evidence"] = value.evidence;
    }
    return out;
}

nlohmann::json artifact_to_json(const artifact & value, bool include_content) {
    nlohmann::json out = {
        {"id", value.id},
        {"proposal_id", value.proposal_id},
        {"mission_id", value.mission_id},
        {"kind", proposal_kind_name(value.kind)},
        {"name", value.name},
        {"content_sha256", value.content_sha256},
        {"admitted_unix_ms", value.admitted_unix_ms},
    };
    if (include_content) {
        out["content"] = value.content;
        out["evidence"] = value.evidence;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Scripted backend
// ---------------------------------------------------------------------------

void scripted_backend::set_response(role actor, const std::string & response, int64_t tokens) {
    answers_[actor] = answer{response, tokens, 0};
}

void scripted_backend::clear() {
    answers_.clear();
}

size_t scripted_backend::calls(role actor) const {
    const auto it = answers_.find(actor);
    return it == answers_.end() ? 0 : it->second.calls;
}

reason_fn scripted_backend::function() {
    return [this](role actor, const std::string &, std::string & output, int64_t & tokens,
            std::string & error) {
        auto it = answers_.find(actor);
        if (it == answers_.end()) {
            error = std::string("no scripted answer for role ") + role_name(actor);
            return false;
        }
        ++it->second.calls;
        output = it->second.text;
        tokens = it->second.tokens;
        return true;
    };
}

// ---------------------------------------------------------------------------
// Governments
// ---------------------------------------------------------------------------

const char * slot_kind_name(slot_kind value) {
    switch (value) {
        case slot_kind::military:   return "military";
        case slot_kind::economic:   return "economic";
        case slot_kind::diplomatic: return "diplomatic";
        case slot_kind::wildcard:   return "wildcard";
    }
    return "unknown";
}

bool parse_slot_kind(const std::string & text, slot_kind & out) {
    if (text == "military")   { out = slot_kind::military;   return true; }
    if (text == "economic")   { out = slot_kind::economic;   return true; }
    if (text == "diplomatic") { out = slot_kind::diplomatic; return true; }
    if (text == "wildcard")   { out = slot_kind::wildcard;   return true; }
    return false;
}

nlohmann::json government_to_json(const government & value) {
    nlohmann::json slots = nlohmann::json::array();
    for (const auto & entry : value.slots) {
        slots.push_back({{"kind", slot_kind_name(entry.kind)}, {"owner", role_name(entry.owner)}});
    }
    nlohmann::json roster = nlohmann::json::object();
    for (const auto & entry : value.roster) {
        roster[role_name(entry.first)] = {
            {"model", entry.second.model},
            {"vision_capable", entry.second.vision_capable},
        };
    }
    return {
        {"id", value.id},
        {"name", value.name},
        {"slots", slots},
        {"agendas", value.agendas},
        {"roster", roster},
        {"vision_model", value.vision_model},
        {"created_unix_ms", value.created_unix_ms},
        {"updated_unix_ms", value.updated_unix_ms},
    };
}

bool government_from_json(const nlohmann::json & value, government & out, std::string & error) {
    if (!value.is_object()) {
        error = "government must be an object";
        return false;
    }
    static const char * allowed[] = {"id", "name", "slots", "agendas", "roster", "vision_model",
            "created_unix_ms", "updated_unix_ms"};
    for (auto it = value.begin(); it != value.end(); ++it) {
        if (std::find_if(std::begin(allowed), std::end(allowed),
                [&](const char * key) { return it.key() == key; }) == std::end(allowed)) {
            error = "unknown government field: " + it.key();
            return false;
        }
    }
    government parsed = out;
    parsed.id   = value.value("id", std::string());
    parsed.name = value.value("name", std::string());
    parsed.slots.clear();
    if (value.contains("slots")) {
        if (!value.at("slots").is_array()) { error = "slots must be an array"; return false; }
        for (const auto & entry : value.at("slots")) {
            if (!entry.is_object()) { error = "slots entries must be objects"; return false; }
            for (auto it = entry.begin(); it != entry.end(); ++it) {
                if (it.key() != "kind" && it.key() != "owner") {
                    error = "unknown slot field: " + it.key();
                    return false;
                }
            }
            slot item;
            if (!parse_slot_kind(entry.value("kind", std::string()), item.kind)) {
                error = "slot kind must be military, economic, diplomatic or wildcard";
                return false;
            }
            if (!parse_role(entry.value("owner", std::string()), item.owner)) {
                error = "slot owner must be manager, planner, engineer or reviewer";
                return false;
            }
            parsed.slots.push_back(item);
        }
    }
    parsed.agendas = value.value("agendas", nlohmann::json::object());
    parsed.roster.clear();
    if (value.contains("roster")) {
        if (!value.at("roster").is_object()) { error = "roster must be an object"; return false; }
        for (auto it = value.at("roster").begin(); it != value.at("roster").end(); ++it) {
            role actor;
            if (!parse_role(it.key(), actor)) { error = "roster key is not a role: " + it.key(); return false; }
            roster_entry seat;
            if (it.value().is_string()) {
                // v1 records stored a plain model reference.
                seat.model = it.value().get<std::string>();
            } else if (it.value().is_object()) {
                for (auto field = it.value().begin(); field != it.value().end(); ++field) {
                    if (field.key() != "model" && field.key() != "vision_capable") {
                        error = "unknown roster field: " + field.key();
                        return false;
                    }
                }
                seat.model = it.value().value("model", std::string());
                seat.vision_capable = it.value().value("vision_capable", false);
            } else {
                error = "roster entries must be a model reference or an object";
                return false;
            }
            parsed.roster[actor] = std::move(seat);
        }
    }
    parsed.vision_model    = value.value("vision_model", std::string());
    parsed.created_unix_ms = value.value("created_unix_ms", int64_t(0));
    parsed.updated_unix_ms = value.value("updated_unix_ms", int64_t(0));
    if (!validate_government(parsed, error)) return false;
    out = parsed;
    return true;
}

bool validate_government(const government & value, std::string & error) {
    if (value.id.empty() || value.id.size() > 128) {
        error = "government id is required and bounded to 128 bytes";
        return false;
    }
    for (const char c : value.id) {
        if (!std::isalnum(static_cast<unsigned char>(c)) && c != '-' && c != '_' && c != '.') {
            error = "government id may only contain letters, digits, '-', '_' and '.'";
            return false;
        }
    }
    if (trim_ascii(value.name).empty() || value.name.size() > 128) {
        error = "government name is required and bounded to 128 bytes";
        return false;
    }
    if (value.slots.empty() || value.slots.size() > 4) {
        error = "a government has 1..4 slots";
        return false;
    }
    std::set<int> kinds;
    int manager_slots = 0;
    for (const auto & entry : value.slots) {
        if (!kinds.insert(static_cast<int>(entry.kind)).second) {
            error = std::string("duplicate slot kind: ") + slot_kind_name(entry.kind);
            return false;
        }
        if (entry.owner == role::manager) ++manager_slots;
    }
    if (manager_slots > 1) {
        error = "at most one slot may be owned by the manager";
        return false;
    }
    if (value.roster.count(role::manager) != 1) {
        error = "exactly one manager is required per government";
        return false;
    }
    for (const auto & entry : value.roster) {
        if (entry.second.model.empty() || entry.second.model.size() > 256) {
            error = std::string("roster entry for ") + role_name(entry.first) +
                    " must reference a non-empty model id (bounded to 256 bytes)";
            return false;
        }
    }
    for (const auto & entry : value.slots) {
        const auto it = value.roster.find(entry.owner);
        if (it == value.roster.end() || it->second.model.empty()) {
            error = std::string("slotted role ") + role_name(entry.owner) + " has no roster entry";
            return false;
        }
    }
    // The designated vision reviewer, when configured, must be one of the
    // roster model references. An absent or unconfigured vision model is not
    // an error: vision_capable defaults to false and the UI simply shows no
    // vision badge.
    if (!value.vision_model.empty()) {
        bool found = false;
        for (const auto & entry : value.roster) {
            if (entry.second.model == value.vision_model) { found = true; break; }
        }
        if (!found) {
            error = "vision_model must reference a model in the roster: " + value.vision_model;
            return false;
        }
        if (value.vision_model.size() > 256) {
            error = "vision_model is bounded to 256 bytes";
            return false;
        }
    }
    if (!value.agendas.is_object()) {
        error = "agendas must be an object of role -> instruction";
        return false;
    }
    for (auto it = value.agendas.begin(); it != value.agendas.end(); ++it) {
        role actor;
        if (!parse_role(it.key(), actor)) { error = "agenda key is not a role: " + it.key(); return false; }
        if (!it.value().is_string() || it.value().get<std::string>().size() > 1024) {
            error = "agenda text must be a string bounded to 1024 bytes";
            return false;
        }
    }
    return true;
}

std::vector<government> preset_governments() {
    // Presets are structure, not a runnable assignment: their model references
    // are the "unassigned" placeholder until a user edits or clones them. A
    // run over a preset is refused by the availability check, not by sharing.
    const std::string placeholder = "unassigned";
    std::vector<government> out;

    government council;
    council.id   = "council";
    council.name = "Council";
    council.slots = {
        {slot_kind::wildcard,   role::manager},
        {slot_kind::military,   role::planner},
        {slot_kind::economic,   role::engineer},
        {slot_kind::diplomatic, role::reviewer},
    };
    council.agendas = {
        {"manager", "Own the mission bounds and decide admissions."},
        {"planner", "Decompose the request into a short plan."},
        {"engineer", "Execute the plan and report evidence."},
        {"reviewer", "Check the work and approve or reject it."},
    };
    for (role actor : {role::manager, role::planner, role::engineer, role::reviewer}) {
        council.roster[actor] = roster_entry{placeholder, false};
    }
    out.push_back(std::move(council));

    government triumvirate;
    triumvirate.id   = "triumvirate";
    triumvirate.name = "Triumvirate";
    triumvirate.slots = {
        {slot_kind::military,   role::planner},
        {slot_kind::economic,   role::engineer},
        {slot_kind::diplomatic, role::reviewer},
    };
    triumvirate.agendas = {
        {"manager", "Lead the mission and keep the three offices in bounds."},
        {"planner", "Propose the next step."},
        {"engineer", "Carry the step out."},
        {"reviewer", "Veto anything unsupported."},
    };
    for (role actor : {role::manager, role::planner, role::engineer, role::reviewer}) {
        triumvirate.roster[actor] = roster_entry{placeholder, false};
    }
    out.push_back(std::move(triumvirate));

    government autocracy;
    autocracy.id   = "autocracy";
    autocracy.name = "Autocracy";
    autocracy.slots = {{slot_kind::wildcard, role::manager}};
    autocracy.agendas = {{"manager", "Decide alone and record the reasoning."}};
    autocracy.roster[role::manager] = roster_entry{placeholder, false};
    out.push_back(std::move(autocracy));

    return out;
}

std::vector<government_role_plan> government_plan(const government & value) {
    std::vector<government_role_plan> out;
    std::set<role> seen;
    auto push = [&](const slot & entry) {
        if (!seen.insert(entry.owner).second) return;
        const auto it = value.roster.find(entry.owner);
        government_role_plan plan;
        plan.actor = entry.owner;
        if (it != value.roster.end()) {
            plan.model = it->second.model;
            plan.vision_capable = it->second.vision_capable;
        }
        out.push_back(std::move(plan));
    };
    for (const auto & entry : value.slots) {
        if (entry.owner == role::manager) push(entry);
    }
    for (const auto & entry : value.slots) {
        if (entry.owner != role::manager) push(entry);
    }
    return out;
}

std::vector<std::string> distinct_models(const std::vector<government> & selected) {
    std::vector<std::string> out;
    std::set<std::string> seen;
    for (const auto & gov : selected) {
        for (const auto & entry : government_plan(gov)) {
            if (entry.model.empty() || !seen.insert(entry.model).second) continue;
            out.push_back(entry.model);
        }
        // A designated vision reviewer is a referenced model too.
        if (!gov.vision_model.empty() && seen.insert(gov.vision_model).second) {
            out.push_back(gov.vision_model);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Sweep backend seam
// ---------------------------------------------------------------------------

bool sweep_backend::load(const std::string & model, std::string & error) {
    if (main_resident_) {
        error = "the main model is still resident; it must be unloaded before loading " + model;
        return false;
    }
    if (!resident_model_.empty()) {
        error = "cannot load " + model + " while " + resident_model_ +
                " is resident (one GPU model at a time)";
        return false;
    }
    if (model.empty()) {
        error = "a model reference is required";
        return false;
    }
    if (!load_impl(model, error)) return false;
    resident_model_ = model;
    return true;
}

bool sweep_backend::query(const std::string & prompt, role actor, std::string & answer,
        std::string & error) {
    if (resident_model_.empty()) {
        error = "no model is resident for the query";
        return false;
    }
    return query_impl(prompt, actor, answer, error);
}

bool sweep_backend::query_image(const sweep_image & image, const std::string & prompt, role actor,
        std::string & answer, std::string & error) {
    if (resident_model_.empty()) {
        error = "no model is resident for the image query";
        return false;
    }
    if (image.path.empty()) {
        error = "an image path is required for an image query";
        return false;
    }
    return query_image_impl(image, prompt, actor, answer, error);
}

bool sweep_backend::unload(const std::string & model, std::string & error) {
    if (resident_model_.empty()) {
        error = "no model is resident to unload";
        return false;
    }
    if (model != resident_model_) {
        error = "refusing to unload " + model + ": " + resident_model_ + " is resident";
        return false;
    }
    if (!unload_impl(model, error)) return false;
    resident_model_.clear();
    return true;
}

bool sweep_backend::unload_main(std::string & error) {
    if (!main_resident_) {
        error = "the main model is already unloaded";
        return false;
    }
    if (!resident_model_.empty()) {
        error = "cannot unload the main model while " + resident_model_ + " is resident";
        return false;
    }
    if (!unload_main_impl(error)) return false;
    main_resident_ = false;
    return true;
}

bool sweep_backend::restore_main(std::string & error) {
    if (main_resident_) {
        error = "the main model is already resident";
        return false;
    }
    if (!resident_model_.empty()) {
        error = "cannot restore the main model while " + resident_model_ + " is resident";
        return false;
    }
    if (!restore_main_impl(error)) return false;
    main_resident_ = true;
    return true;
}

bool sweep_backend::available(const std::string &, std::string &) const {
    return true;
}

bool sweep_backend::vision_capable(const std::string &, std::string & error) const {
    error = "vision capability is not known to this backend";
    return false;
}

void scripted_sweep_backend::set_answer(role actor, const std::string & text, int64_t tokens) {
    answers_[actor] = answer{text, tokens, false, std::string()};
}

void scripted_sweep_backend::set_failure(role actor, const std::string & error) {
    answers_[actor] = answer{std::string(), 1, true, error};
}

void scripted_sweep_backend::set_vision_capable(const std::vector<std::string> & models) {
    for (const auto & model : models) vision_models_.insert(model);
}

void scripted_sweep_backend::set_image_answer(const std::string & text, int64_t tokens) {
    image_answer_ = answer{text, tokens, false, std::string()};
    has_image_answer_ = true;
}

void scripted_sweep_backend::set_image_failure(const std::string & error) {
    image_answer_ = answer{std::string(), 1, true, error};
    has_image_answer_ = true;
}

void scripted_sweep_backend::fail_load(const std::string & model, const std::string & error) {
    load_failures_[model] = error;
}

void scripted_sweep_backend::fail_unload(const std::string & model, const std::string & error) {
    unload_failures_[model] = error;
}

void scripted_sweep_backend::fail_main(const std::string & error) {
    main_failure_ = error;
}

void scripted_sweep_backend::set_unavailable(const std::vector<std::string> & models) {
    for (const auto & model : models) unavailable_.insert(model);
}

void scripted_sweep_backend::set_cpu_helper_model(const std::string & model) {
    cpu_helper_model_ = model;
}

void scripted_sweep_backend::set_main_model(const std::string & model) {
    main_model_ = model;
}

void scripted_sweep_backend::on_query(std::function<void(const std::string &, role)> fn) {
    on_query_ = std::move(fn);
}

size_t scripted_sweep_backend::count(const std::string & event) const {
    return static_cast<size_t>(std::count(events_.begin(), events_.end(), event));
}

size_t scripted_sweep_backend::count_prefix(const std::string & prefix) const {
    size_t out = 0;
    for (const auto & event : events_) {
        if (event.rfind(prefix, 0) == 0) ++out;
    }
    return out;
}

bool scripted_sweep_backend::load_impl(const std::string & model, std::string & error) {
    events_.push_back("load:" + model);
    if (!cpu_helper_model_.empty() && model == cpu_helper_model_) {
        // Loading the CPU helper through the GPU seam is itself a violation.
        events_.push_back("load_cpu_helper");
        error = "the CPU helper is not loaded through the sweep seam";
        return false;
    }
    const auto it = load_failures_.find(model);
    if (it != load_failures_.end()) {
        error = it->second;
        return false;
    }
    return true;
}

bool scripted_sweep_backend::query_impl(const std::string &, role actor, std::string & answer,
        std::string & error) {
    const std::string model = resident_model();
    events_.push_back(std::string("query:") + role_name(actor) + ":" + model);
    if (on_query_) on_query_(model, actor);
    const auto it = answers_.find(actor);
    if (it == answers_.end()) {
        error = std::string("no scripted answer for role ") + role_name(actor);
        return false;
    }
    if (it->second.fail) {
        error = it->second.error;
        return false;
    }
    answer = it->second.text;
    answers_log_.push_back(answer);
    return true;
}

bool scripted_sweep_backend::unload_impl(const std::string & model, std::string & error) {
    events_.push_back("unload:" + model);
    if (!cpu_helper_model_.empty() && model == cpu_helper_model_) {
        events_.push_back("unload_cpu_helper");
        error = "the CPU helper must never be unloaded by a sweep";
        return false;
    }
    const auto it = unload_failures_.find(model);
    if (it != unload_failures_.end()) {
        error = it->second;
        return false;
    }
    return true;
}

bool scripted_sweep_backend::unload_main_impl(std::string & error) {
    events_.push_back("main_unload" + (main_model_.empty() ? std::string() : ":" + main_model_));
    if (!main_failure_.empty()) {
        error = main_failure_;
        return false;
    }
    return true;
}

bool scripted_sweep_backend::restore_main_impl(std::string & error) {
    events_.push_back("main_restore" + (main_model_.empty() ? std::string() : ":" + main_model_));
    if (!main_failure_.empty()) {
        error = main_failure_;
        return false;
    }
    return true;
}

bool scripted_sweep_backend::available(const std::string & model, std::string & error) const {
    ++unavailable_checks_;
    if (unavailable_.count(model)) {
        error = "model is unavailable: " + model;
        return false;
    }
    return true;
}

bool scripted_sweep_backend::vision_capable(const std::string & model, std::string & error) const {
    if (vision_models_.count(model)) return true;
    error = "model is not vision capable: " + model;
    return false;
}

bool scripted_sweep_backend::query_image_impl(const sweep_image & image, const std::string &,
        role actor, std::string & answer, std::string & error) {
    events_.push_back(std::string("query_image:") + role_name(actor) + ":" + resident_model() +
            ":" + (image.sha256.empty() ? std::string("no-hash") : image.sha256.substr(0, 12)));
    if (!has_image_answer_) {
        error = "no scripted image answer";
        return false;
    }
    if (image_answer_.fail) {
        error = image_answer_.error;
        return false;
    }
    answer = image_answer_.text;
    answers_log_.push_back(answer);
    return true;
}

// ---------------------------------------------------------------------------
// Sweep run records
// ---------------------------------------------------------------------------

const char * run_state_name(run_state value) {
    switch (value) {
        case run_state::running:   return "running";
        case run_state::completed: return "completed";
        case run_state::failed:    return "failed";
        case run_state::aborted:   return "aborted";
    }
    return "unknown";
}

bool run_state_terminal(run_state value) {
    return value != run_state::running;
}

nlohmann::json sweep_run_to_json(const sweep_run & value) {
    nlohmann::json governments = nlohmann::json::array();
    for (const auto & gov : value.governments) {
        nlohmann::json roles = nlohmann::json::array();
        for (const auto & entry : gov.roles) {
            roles.push_back({
                {"index", entry.index},
                {"role", role_name(entry.actor)},
                {"model", entry.model},
                {"prompt", entry.prompt},
                {"answer", entry.answer},
                {"ok", entry.ok},
                {"error", entry.error},
                {"tokens", entry.tokens},
                {"vision_capable", entry.vision_capable},
                {"handoff", entry.handoff},
            });
        }
        governments.push_back({
            {"government_id", gov.government_id},
            {"government_name", gov.government_name},
            {"mission_id", gov.mission_id},
            {"ok", gov.ok},
            {"error", gov.error},
            {"roles", roles},
        });
    }
    return {
        {"id", value.id},
        {"prompt", value.prompt},
        {"government_ids", value.government_ids},
        {"options", {{"continue_on_error", value.options.continue_on_error},
                     {"max_governments", value.options.max_governments}}},
        {"state", run_state_name(value.state)},
        {"governments", governments},
        {"models", value.models},
        {"image", {{"media_type", value.image.media_type},
                   {"bytes", value.image.bytes},
                   {"sha256", value.image.sha256}}},
        {"created_unix_ms", value.created_unix_ms},
        {"started_unix_ms", value.started_unix_ms},
        {"finished_unix_ms", value.finished_unix_ms},
        {"stop_reason", value.stop_reason},
        {"main_unloaded", value.main_unloaded},
        {"main_restored", value.main_restored},
        {"main_error", value.main_error},
    };
}

// ---------------------------------------------------------------------------
// runtime: construction and durable store
// ---------------------------------------------------------------------------

runtime::runtime() = default;
runtime::~runtime() = default;

void runtime::close() {
    std::lock_guard<std::mutex> lock(mutex_);
    open_ = false;
    dir_.clear();
    journal_path_.clear();
    snapshot_dir_.clear();
    artifacts_path_.clear();
    receipts_path_.clear();
    journal_seq_ = 0;
    last_hash_.clear();
    missions_.clear();
    proposals_.clear();
    artifacts_.clear();
    governments_.clear();
    runs_.clear();
    abort_requests_.clear();
    run_serial_ = 0;
    snapshot_seq_.clear();
    receipts_ = server_agent_safety::AgentLedger();
    last_error_.clear();
}

bool runtime::is_open() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return open_;
}

bool runtime::open(const std::string & dir, std::string * error) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (open_) {
        if (error) *error = "argus runtime is already open";
        return false;
    }
    try {
        if (dir.empty()) throw std::runtime_error("argus runtime directory is required");
        dir_ = dir;
        server_skill_storage::writer_lock writer(std::filesystem::u8path(dir));
        journal_lock_held_ = true;
        const bool ok = open_locked(dir, true, error);
        journal_lock_held_ = false;
        return ok;
    } catch (const std::exception & e) {
        journal_lock_held_ = false;
        if (error) *error = e.what();
        last_error_ = e.what();
        return false;
    }
}

bool runtime::journal_tip_matches_locked(std::string & error) const {
    try {
        const auto path = std::filesystem::u8path(journal_path_);
        if (!std::filesystem::exists(path)) return journal_seq_ == 0;
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) throw std::runtime_error("cannot read argus journal tip");
        std::streamoff end = in.tellg();
        if (end == 0) return journal_seq_ == 0;
        // Read just the last complete record. The full chain is verified on
        // open/refresh; checking this tip prevents concurrent stale writers.
        in.seekg(end - 1);
        char last = 0;
        if (!in.get(last) || last != '\n') throw std::runtime_error("argus journal has an incomplete tail");
        --end;
        std::string line;
        while (end > 0) {
            const std::streamoff start = std::max<std::streamoff>(0, end - 4096);
            std::string block(static_cast<size_t>(end - start), '\0');
            in.seekg(start);
            if (!in.read(block.data(), static_cast<std::streamsize>(block.size())))
                throw std::runtime_error("cannot read argus journal tail");
            if (line.empty()) {
                // Legacy stores may have blank lines after the final record.
                while (!block.empty() && (block.back() == '\n' || block.back() == '\r')) block.pop_back();
            }
            const auto newline = block.rfind('\n');
            line.insert(0, newline == std::string::npos ? block : block.substr(newline + 1));
            if (newline != std::string::npos) break;
            end = start;
        }
        if (line.empty()) return journal_seq_ == 0;
        const auto record = record_from_json(nlohmann::json::parse(line));
        if (record_hash(record) != record.hash) throw std::runtime_error("argus journal tail hash differs");
        if (record.seq == journal_seq_ && record.hash == last_hash_) return true;
        error = "argus journal advanced in another process";
        return false;
    } catch (const std::exception & e) { error = e.what(); return false; }
}

bool runtime::refresh_if_stale(std::string * error) {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (dir_.empty()) { if (error) *error = "argus directory is unavailable"; return false; }
    try {
        server_skill_storage::writer_lock writer(std::filesystem::u8path(dir_));
        std::string local;
        if (open_ && journal_tip_matches_locked(local)) return true;
        for (const auto & run : runs_) {
            if (!run_state_terminal(run.second.state)) {
                if (error) *error = "cannot refresh an active Argus run";
                return false;
            }
        }
        const std::string dir = dir_;
        journal_lock_held_ = true;
        const bool ok = open_locked(dir, false, error);
        journal_lock_held_ = false;
        return ok;
    } catch (const std::exception & e) {
        journal_lock_held_ = false;
        if (error) *error = e.what();
        return false;
    }
}

bool runtime::open_locked(const std::string & dir, bool reconcile_runs, std::string * error) {
    // Rebuild from the verified journal, discarding only the process-local
    // view. Backend callbacks and configured policies remain installed.
    open_ = false;
    missions_.clear(); proposals_.clear(); artifacts_.clear(); governments_.clear(); runs_.clear();
    abort_requests_.clear(); snapshot_seq_.clear(); run_serial_ = 0; journal_seq_ = 0;
    last_hash_.clear(); presets_seeded_ = false;
    receipts_ = server_agent_safety::AgentLedger();
    auto fail = [&](const std::string & message) {
        if (error) *error = message;
        last_error_ = message;
        missions_.clear();
        proposals_.clear();
        artifacts_.clear();
        governments_.clear();
        runs_.clear();
        abort_requests_.clear();
        run_serial_ = 0;
        snapshot_seq_.clear();
        journal_seq_ = 0;
        last_hash_.clear();
        receipts_ = server_agent_safety::AgentLedger();
        receipts_path_.clear();
        open_ = false;
        return false;
    };
    if (dir.empty()) return fail("argus runtime directory is required");

    dir_ = dir;
    const std::filesystem::path root = std::filesystem::u8path(dir_);
    journal_path_ = (root / "journal.jsonl").u8string();
    snapshot_dir_ = (root / "snapshots").u8string();
    artifacts_path_ = (root / "artifacts.jsonl").u8string();
    receipts_path_ = (root / "receipts.jsonl").u8string();

    std::error_code ec;
    std::filesystem::create_directories(root, ec);
    if (ec && !std::filesystem::is_directory(root)) return fail("cannot create argus directory: " + ec.message());
    std::filesystem::create_directories(std::filesystem::u8path(snapshot_dir_), ec);
    if (ec && !std::filesystem::is_directory(std::filesystem::u8path(snapshot_dir_))) {
        return fail("cannot create argus snapshot directory: " + ec.message());
    }

    // 1. Verify the append-only journal hash chain.
    std::vector<journal_record> records;
    if (std::filesystem::exists(std::filesystem::u8path(journal_path_))) {
        std::ifstream in(std::filesystem::u8path(journal_path_), std::ios::binary);
        if (!in) return fail("cannot read argus journal");
        std::string line;
        uint64_t line_no = 0;
        uint64_t expected_seq = 1;
        std::string prev_hash;
        while (std::getline(in, line)) {
            ++line_no;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            journal_record record;
            try {
                record = record_from_json(nlohmann::json::parse(line));
            } catch (const std::exception & ex) {
                return fail("malformed argus journal record at line " + std::to_string(line_no) + ": " + ex.what());
            }
            if (record.seq != expected_seq) {
                return fail("argus journal sequence gap at line " + std::to_string(line_no));
            }
            if (record.prev_hash != prev_hash) {
                return fail("argus journal chain break at line " + std::to_string(line_no));
            }
            if (record_hash(record) != record.hash) {
                return fail("argus journal record hash mismatch at line " + std::to_string(line_no));
            }
            prev_hash = record.hash;
            ++expected_seq;
            records.push_back(std::move(record));
        }
    }

    // 2. Load snapshots as a replay cache. A malformed snapshot is ignored and
    // the journal reconstructs the state; a snapshot ahead of the journal is a
    // real inconsistency and fails closed.
    const uint64_t journal_tip = records.empty() ? 0 : records.back().seq;
    if (std::filesystem::exists(std::filesystem::u8path(snapshot_dir_))) {
        for (const auto & entry : std::filesystem::directory_iterator(std::filesystem::u8path(snapshot_dir_), ec)) {
            if (ec) break;
            if (!entry.is_regular_file() || entry.path().extension() != ".json") continue;
            nlohmann::json snapshot;
            try {
                snapshot = nlohmann::json::parse(read_text_file(entry.path()));
            } catch (...) {
                continue; // replay from the journal
            }
            if (!snapshot.is_object() || !snapshot.contains("mission") || !snapshot.contains("journal_seq")) continue;
            uint64_t seq = 0;
            try {
                if (!snapshot.at("journal_seq").is_number_unsigned()) continue;
                seq = snapshot.at("journal_seq").get<uint64_t>();
            } catch (...) {
                continue; // replay from the journal
            }
            if (seq > journal_tip) return fail("argus snapshot is ahead of the journal: " + entry.path().filename().u8string());
            try {
                mission loaded = mission_from_json(snapshot.at("mission"));
                missions_[loaded.id] = loaded;
                if (snapshot.contains("proposals") && snapshot.at("proposals").is_array()) {
                    for (const auto & entry_json : snapshot.at("proposals")) {
                        proposal loaded_proposal = proposal_from_json(entry_json);
                        proposals_[loaded_proposal.id] = loaded_proposal;
                    }
                }
                snapshot_seq_[loaded.id] = seq;
            } catch (...) {
                // Ignore a partially written cache entry.
            }
        }
    }

    // 3. Replay journal records newer than each mission's snapshot.
    try {
        for (const auto & record : records) {
            uint64_t snapshot_seq = 0;
            const auto it = snapshot_seq_.find(record.mission_id);
            if (it != snapshot_seq_.end()) snapshot_seq = it->second;
            if (record.seq > snapshot_seq) apply_record(record);
        }
    } catch (const std::exception & ex) {
        return fail(std::string("argus journal replay failed: ") + ex.what());
    }
    journal_seq_ = journal_tip;
    last_hash_ = records.empty() ? std::string() : records.back().hash;

    // 4. Load the durable artifact store. Orphan artifacts (written before a
    // failed journal append) are ignored; a corrupt committed artifact fails
    // closed.
    if (std::filesystem::exists(std::filesystem::u8path(artifacts_path_))) {
        std::ifstream in(std::filesystem::u8path(artifacts_path_), std::ios::binary);
        if (!in) return fail("cannot read argus artifact store");
        std::string line;
        uint64_t line_no = 0;
        while (std::getline(in, line)) {
            ++line_no;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            artifact loaded;
            try {
                loaded = artifact_from_json(nlohmann::json::parse(line));
            } catch (const std::exception & ex) {
                return fail("malformed argus artifact at line " + std::to_string(line_no) + ": " + ex.what());
            }
            if (loaded.content_sha256 != sha256_hex(loaded.content.dump())) {
                return fail("argus artifact content hash mismatch at line " + std::to_string(line_no));
            }
            artifacts_[loaded.id] = std::move(loaded);
        }
    }
    // Only admitted artifacts are reachable; drop crash leftovers.
    for (auto it = artifacts_.begin(); it != artifacts_.end();) {
        const auto p = proposals_.find(it->second.proposal_id);
        if (p == proposals_.end() || p->second.state != proposal_state::admitted) {
            it = artifacts_.erase(it);
        } else {
            ++it;
        }
    }
    for (const auto & entry : proposals_) {
        if (entry.second.state != proposal_state::admitted) continue;
        bool found = false;
        for (const auto & stored : artifacts_) {
            if (stored.second.proposal_id == entry.second.id) { found = true; break; }
        }
        if (!found) return fail("admitted argus proposal has no durable artifact: " + entry.second.id);
    }

    // 5. Receipts are the mirrored AgentLedger chain; a corrupt chain is
    // surfaced instead of being silently replaced.
    std::string receipts_error;
    if (!receipts_.open_persistent(receipts_path_, 100000, 64 * 1024 * 1024, &receipts_error)) {
        return fail(receipts_error.empty() ? "cannot open argus receipts ledger" : receipts_error);
    }

    // 6. Seed the built-in governments once. The marker record keeps a user
    // deletion of a preset deleted across reloads.
    std::string seed_error;
    if (!seed_presets_locked(seed_error)) return fail(seed_error);
    // 7. Reconcile runs interrupted by a restart: their state is durable, so an
    // active run left behind by a crash is closed honestly instead of showing
    // as active forever.
    if (reconcile_runs) reconcile_runs_locked();
    // 8. Reconcile the submission forest: a crash between a terminal record and
    // its return is repaired, orphans and cycles are closed instead of running
    // forever. Nothing is appended when the journal is already consistent.
    if (reconcile_runs) reconcile_submissions_locked();

    open_ = true;
    last_error_.clear();
    return true;
}

// ---------------------------------------------------------------------------
// Journal, snapshot and receipts
// ---------------------------------------------------------------------------

bool runtime::append_and_apply(const std::string & type, const std::string & mission_id,
        role actor, const nlohmann::json & payload, std::string & error) {
    std::unique_ptr<server_skill_storage::writer_lock> writer;
    if (!journal_lock_held_) {
        try { writer = std::make_unique<server_skill_storage::writer_lock>(std::filesystem::u8path(dir_)); }
        catch (const std::exception & e) { error = e.what(); last_error_ = error; return false; }
        if (!journal_tip_matches_locked(error)) {
            if (error.empty()) error = "argus journal no longer matches the opened process state";
            last_error_ = error;
            return false;
        }
    }
    journal_record record;
    record.seq = journal_seq_ + 1;
    record.at_unix_ms = clock_ ? clock_() : now_unix_ms();
    record.type = type;
    record.mission_id = mission_id;
    record.role = role_name(actor);
    record.payload = payload;
    record.prev_hash = last_hash_;
    record.hash = record_hash(record);

    std::ofstream out(std::filesystem::u8path(journal_path_), std::ios::app | std::ios::binary);
    if (!out) {
        error = "cannot open argus journal for append";
        last_error_ = error;
        return false;
    }
    out << record_to_json(record).dump() << "\n";
    out.flush();
    if (!out) {
        error = "cannot write argus journal record";
        last_error_ = error;
        return false;
    }
    const uint64_t prev_seq = journal_seq_;
    const std::string prev_hash = last_hash_;
    try {
        apply_record(record);
    } catch (const std::exception & ex) {
        journal_seq_ = prev_seq;
        last_hash_ = prev_hash;
        open_ = false;
        error = std::string("cannot apply argus journal record: ") + ex.what();
        last_error_ = error;
        return false;
    }
    journal_seq_ = record.seq;
    last_hash_ = record.hash;
    if (!mission_id.empty()) {
        std::string snapshot_error;
        if (!write_snapshot(mission_id, snapshot_error)) last_error_ = snapshot_error;
    }
    append_receipt(record);
    return true;
}

void runtime::apply_record(const journal_record & record) {
    const auto & p = record.payload;
    const std::string & type = record.type;
    if (type == "mission_started") {
        mission created;
        created.id = p.at("mission_id").get<std::string>();
        // A second start for one id is corruption, not a silent overwrite of
        // whatever state the first one accumulated.
        if (missions_.count(created.id)) {
            throw std::runtime_error("duplicate mission id in the argus journal: " + created.id);
        }
        created.goal = p.value("goal", std::string());
        std::string budgets_error;
        budgets_from_json(p.value("budgets", nlohmann::json::object()), created.bounds, budgets_error);
        created.state = mission_state::running;
        created.created_unix_ms = p.value("created_unix_ms", int64_t(0));
        created.started_unix_ms = p.value("started_unix_ms", int64_t(0));
        created.run_id = p.value("run_id", std::string());
        // mission_started is always a root record: parent fields are never
        // taken from it, so a forged payload cannot claim a tree position.
        created.parent_id.clear();
        created.root_id = created.id;
        created.depth = 0;
        tree_budgets_from_json(p.value("tree", nlohmann::json::object()), created.tree, budgets_error);
        created.round_table = p.value("round_table", nlohmann::json::object());
        missions_[created.id] = created;
        return;
    }
    if (type == "mission_round_table") {
        mission & target = missions_.at(p.at("mission_id").get<std::string>());
        target.round_table = p.at("round_table");
        if (p.contains("step")) {
            target.steps.push_back(step_from_json(p.at("step")));
            target.tokens_used += target.steps.back().tokens;
        }
        if (p.value("complete", false)) {
            target.state = mission_state::completed;
            target.finished_unix_ms = record.at_unix_ms;
            target.stop_reason.clear();
        } else if (!mission_state_terminal(target.state)) {
            target.state = target.round_table.value("phase", std::string()) == "review"
                    ? mission_state::reviewing : mission_state::running;
        }
        return;
    }
    if (type == "mission_spawned") {
        mission created;
        created.id = p.at("mission_id").get<std::string>();
        if (missions_.count(created.id)) {
            throw std::runtime_error("duplicate mission id in the argus journal: " + created.id);
        }
        created.parent_id = p.at("parent_id").get<std::string>();
        const auto parent = missions_.find(created.parent_id);
        if (parent == missions_.end()) {
            throw std::runtime_error("spawned mission has no parent in the argus journal: " + created.id);
        }
        // Depth and root are recomputed from the real parent, never trusted
        // from the payload.
        created.root_id = parent->second.root_id.empty() ? parent->second.id : parent->second.root_id;
        created.depth = parent->second.depth + 1;
        created.goal = p.value("goal", std::string());
        std::string budgets_error;
        budgets_from_json(p.value("budgets", nlohmann::json::object()), created.bounds, budgets_error);
        created.state = mission_state::running;
        created.created_unix_ms = p.value("created_unix_ms", int64_t(0));
        created.started_unix_ms = p.value("started_unix_ms", int64_t(0));
        // The tree budget is the root's; a record can only narrow it.
        created.tree = parent->second.tree;
        if (p.contains("tree") && p.at("tree").is_object() && !p.at("tree").empty()) {
            tree_budgets recorded;
            if (tree_budgets_from_json(p.at("tree"), recorded, budgets_error)) {
                created.tree.max_depth         = std::min(created.tree.max_depth, recorded.max_depth);
                created.tree.max_missions      = std::min(created.tree.max_missions, recorded.max_missions);
                created.tree.max_total_steps   = narrower_cap(created.tree.max_total_steps, recorded.max_total_steps);
                created.tree.max_total_tokens  = narrower_cap(created.tree.max_total_tokens, recorded.max_total_tokens);
                created.tree.max_total_wall_ms = narrower_cap(created.tree.max_total_wall_ms, recorded.max_total_wall_ms);
            }
        }
        // Replay must stay bounded on hostile or buggy state: a chain over the
        // hard ceiling, a missing ancestor or a repeated goal closes the
        // mission instead of walking forever.
        if (created.depth > max_supported_mission_depth) {
            created.state = mission_state::bounded;
            created.stop_reason = "submission depth exceeds the hard ceiling during replay";
            created.finished_unix_ms = created.started_unix_ms;
        } else {
            std::string ancestor = created.parent_id;
            std::set<std::string> seen;
            const std::string goal_key = normalize_goal(created.goal);
            for (int hop = 0; hop <= max_supported_mission_depth + 1 && !ancestor.empty(); ++hop) {
                if (!seen.insert(ancestor).second) {
                    created.state = mission_state::bounded;
                    created.stop_reason = "submission cycle detected during replay";
                    created.finished_unix_ms = created.started_unix_ms;
                    break;
                }
                const auto it = missions_.find(ancestor);
                if (it == missions_.end()) {
                    created.state = mission_state::bounded;
                    created.stop_reason = "submission chain is broken during replay";
                    created.finished_unix_ms = created.started_unix_ms;
                    break;
                }
                if (!goal_key.empty() && normalize_goal(it->second.goal) == goal_key) {
                    created.state = mission_state::bounded;
                    created.stop_reason = "submission goal repeats an ancestor during replay";
                    created.finished_unix_ms = created.started_unix_ms;
                    break;
                }
                ancestor = it->second.parent_id;
            }
        }
        missions_[created.id] = created;
        return;
    }
    if (type == "mission_returned") {
        const auto it = missions_.find(p.at("mission_id").get<std::string>());
        if (it == missions_.end()) {
            throw std::runtime_error("return record for an unknown mission: " +
                    p.at("mission_id").get<std::string>());
        }
        // Idempotent: a crash repair may append the same return twice.
        it->second.returned = true;
        it->second.return_reason = p.value("reason", std::string());
        it->second.returned_unix_ms = p.value("returned_unix_ms", int64_t(0));
        return;
    }
    if (type == "mission_promoted") {
        const auto it = missions_.find(p.at("mission_id").get<std::string>());
        if (it == missions_.end()) {
            throw std::runtime_error("promotion record for an unknown mission: " +
                    p.at("mission_id").get<std::string>());
        }
        it->second.promoted = true;
        it->second.promotion_summary = p.value("summary", std::string());
        it->second.promoted_unix_ms = p.value("promoted_unix_ms", int64_t(0));
        return;
    }
    if (type == "mission_spawn_refused") {
        // Audit only: the parent keeps its state.
        return;
    }
    if (type == "mission_step") {
        mission & target = missions_.at(p.at("mission_id").get<std::string>());
        target.steps.push_back(step_from_json(p.at("step")));
        target.tokens_used = p.value("tokens_used", target.tokens_used);
        return;
    }
    if (type == "mission_steered") {
        mission & target = missions_.at(p.at("mission_id").get<std::string>());
        steer_note n;
        n.note_id = p.value("note_id", std::string());
        n.mission_id = target.id;
        n.target = p.value("target", std::string("argus"));
        n.text = p.value("text", std::string());
        n.source = p.value("source", std::string("voice"));
        n.queued_unix_ms = p.value("queued_unix_ms", int64_t(0));
        n.applied_unix_ms = p.value("applied_unix_ms", int64_t(0));
        n.applied_at_step = p.value("applied_at_step", -1);
        n.applied = true;
        target.steering_applied.push_back(std::move(n));
        if (target.steering_applied.size() > kMaxSteerAppliedHistory) {
            target.steering_applied.erase(target.steering_applied.begin(),
                target.steering_applied.begin() + static_cast<std::ptrdiff_t>(target.steering_applied.size() - kMaxSteerAppliedHistory));
        }
        return;
    }
    if (type == "trigger_worker_finished") {
        mission & target = missions_.at(p.at("mission_id").get<std::string>());
        target.steps.push_back(step_from_json(p.at("step")));
        target.tokens_used = p.at("tokens_used").get<int64_t>();
        const auto state = p.at("state").get<std::string>();
        target.state = state == "completed" ? mission_state::completed :
                state == "bounded" ? mission_state::bounded : mission_state::aborted;
        target.stop_reason = p.at("reason").get<std::string>();
        target.finished_unix_ms = p.at("finished_unix_ms").get<int64_t>();
        return;
    }
    if (type == "mission_bounded") {
        mission & target = missions_.at(p.at("mission_id").get<std::string>());
        target.state = mission_state::bounded;
        target.stop_reason = p.value("reason", std::string("bound reached"));
        target.finished_unix_ms = p.value("finished_unix_ms", int64_t(0));
        return;
    }
    if (type == "mission_aborted") {
        mission & target = missions_.at(p.at("mission_id").get<std::string>());
        target.state = mission_state::aborted;
        target.stop_reason = p.value("reason", std::string("aborted"));
        target.finished_unix_ms = p.value("finished_unix_ms", int64_t(0));
        return;
    }
    if (type == "mission_completed") {
        mission & target = missions_.at(p.at("mission_id").get<std::string>());
        target.state = mission_state::completed;
        target.finished_unix_ms = p.value("finished_unix_ms", int64_t(0));
        return;
    }
    if (type == "mission_rejected") {
        mission & target = missions_.at(p.at("mission_id").get<std::string>());
        target.state = mission_state::rejected;
        target.finished_unix_ms = p.value("finished_unix_ms", int64_t(0));
        return;
    }
    if (type == "proposal_staged") {
        proposal staged;
        staged.id = p.at("proposal_id").get<std::string>();
        staged.mission_id = p.at("mission_id").get<std::string>();
        parse_proposal_kind(p.value("kind", std::string("memory")), staged.kind);
        if (!parse_role(p.value("author", std::string("planner")), staged.author)) staged.author = role::planner;
        staged.name = p.value("name", std::string());
        staged.content = p.value("content", nlohmann::json::object());
        staged.evidence = p.value("evidence", nlohmann::json::object());
        staged.content_sha256 = p.value("content_sha256", std::string());
        staged.state = proposal_state::staged;
        staged.created_unix_ms = p.value("created_unix_ms", int64_t(0));
        proposals_[staged.id] = staged;
        mission & target = missions_.at(staged.mission_id);
        if (std::find(target.proposal_ids.begin(), target.proposal_ids.end(), staged.id) == target.proposal_ids.end()) {
            target.proposal_ids.push_back(staged.id);
        }
        return;
    }
    if (type == "proposal_reviewing") {
        proposal & target = proposals_.at(p.at("proposal_id").get<std::string>());
        target.state = proposal_state::reviewing;
        mission & owner = missions_.at(target.mission_id);
        if (!mission_state_terminal(owner.state)) owner.state = mission_state::reviewing;
        return;
    }
    if (type == "proposal_approved") {
        proposal & target = proposals_.at(p.at("proposal_id").get<std::string>());
        target.state = proposal_state::approved;
        target.review = review_from_json(p.value("review", nlohmann::json::object()));
        target.verified = true;
        target.verification_detail = p.value("verification_detail", std::string());
        target.decided_unix_ms = p.value("decided_unix_ms", int64_t(0));
        return;
    }
    if (type == "proposal_rejected") {
        proposal & target = proposals_.at(p.at("proposal_id").get<std::string>());
        target.state = proposal_state::rejected;
        target.decision_reason = p.value("reason", std::string());
        if (p.contains("review")) target.review = review_from_json(p.at("review"));
        target.decided_unix_ms = p.value("decided_unix_ms", int64_t(0));
        mission & owner = missions_.at(target.mission_id);
        if (!mission_state_terminal(owner.state)) owner.state = mission_state::running;
        return;
    }
    if (type == "proposal_admitted") {
        proposal & target = proposals_.at(p.at("proposal_id").get<std::string>());
        target.state = proposal_state::admitted;
        target.decision_reason = p.value("reason", std::string());
        target.decided_unix_ms = p.value("admitted_unix_ms", int64_t(0));
        mission & owner = missions_.at(target.mission_id);
        if (!mission_state_terminal(owner.state)) owner.state = mission_state::running;
        return;
    }
    if (type == "government_created" || type == "government_updated") {
        government loaded;
        std::string error;
        if (!government_from_json(p.at("government"), loaded, error)) {
            throw std::runtime_error("government record is invalid: " + error);
        }
        governments_[loaded.id] = std::move(loaded);
        return;
    }
    if (type == "government_deleted") {
        governments_.erase(p.at("government_id").get<std::string>());
        return;
    }
    if (type == "government_presets_seeded") {
        presets_seeded_ = true;
        return;
    }
    if (type == "run_started") {
        sweep_run created;
        created.id    = p.at("run_id").get<std::string>();
        created.prompt = p.value("prompt", std::string());
        if (p.contains("government_ids") && p.at("government_ids").is_array()) {
            for (const auto & id : p.at("government_ids")) {
                if (id.is_string()) created.government_ids.push_back(id.get<std::string>());
            }
        }
        const auto options = p.value("options", nlohmann::json::object());
        created.options.continue_on_error = options.value("continue_on_error", false);
        created.options.max_governments   = options.value("max_governments", 4);
        if (p.contains("models") && p.at("models").is_array()) {
            for (const auto & model : p.at("models")) {
                if (model.is_string()) created.models.push_back(model.get<std::string>());
            }
        }
        if (p.contains("image") && p.at("image").is_object()) {
            const auto & image = p.at("image");
            created.image.media_type = image.value("media_type", std::string());
            created.image.bytes      = image.value("bytes", uint64_t(0));
            created.image.sha256     = image.value("sha256", std::string());
            // The path is not persisted: the journal records the identity only.
        }
        created.created_unix_ms = p.value("created_unix_ms", int64_t(0));
        created.started_unix_ms = p.value("started_unix_ms", int64_t(0));
        runs_[created.id] = std::move(created);
        ++run_serial_;
        return;
    }
    if (type == "run_government_started") {
        sweep_run & owner = runs_.at(p.at("run_id").get<std::string>());
        sweep_government_record gov;
        gov.government_id   = p.value("government_id", std::string());
        gov.government_name = p.value("government_name", std::string());
        gov.mission_id      = p.value("mission_id", std::string());
        owner.governments.push_back(std::move(gov));
        return;
    }
    if (type == "run_role_completed") {
        sweep_run & owner = runs_.at(p.at("run_id").get<std::string>());
        const std::string government_id = p.value("government_id", std::string());
        for (auto & gov : owner.governments) {
            if (gov.government_id != government_id) continue;
            sweep_role_record entry;
            entry.index  = p.value("index", 0);
            if (!parse_role(p.value("role", std::string()), entry.actor)) entry.actor = role::manager;
            entry.model  = p.value("model", std::string());
            entry.ok     = p.value("ok", false);
            entry.error  = p.value("error", std::string());
            entry.tokens = p.value("tokens", int64_t(0));
            entry.vision_capable = p.value("vision_capable", false);
            entry.handoff = p.value("handoff", false);
            gov.roles.push_back(std::move(entry));
            break;
        }
        return;
    }
    if (type == "run_government_finished") {
        sweep_run & owner = runs_.at(p.at("run_id").get<std::string>());
        const std::string government_id = p.value("government_id", std::string());
        for (auto & gov : owner.governments) {
            if (gov.government_id != government_id) continue;
            gov.ok    = p.value("ok", false);
            gov.error = p.value("error", std::string());
            break;
        }
        return;
    }
    if (type == "run_finished") {
        sweep_run & owner = runs_.at(p.at("run_id").get<std::string>());
        const std::string state = p.value("state", std::string("failed"));
        if (state == "completed") owner.state = run_state::completed;
        else if (state == "aborted") owner.state = run_state::aborted;
        else if (state == "running") owner.state = run_state::running;
        else owner.state = run_state::failed;
        owner.stop_reason      = p.value("stop_reason", std::string());
        owner.main_unloaded    = p.value("main_unloaded", false);
        owner.main_restored    = p.value("main_restored", false);
        owner.main_error       = p.value("main_error", std::string());
        owner.finished_unix_ms = p.value("finished_unix_ms", int64_t(0));
        return;
    }
    // action_refused changes no state.
}

bool runtime::write_snapshot(const std::string & mission_id, std::string & error) {
    const auto it = missions_.find(mission_id);
    if (it == missions_.end()) return true;
    nlohmann::json proposals = nlohmann::json::array();
    for (const auto & id : it->second.proposal_ids) {
        const auto p = proposals_.find(id);
        if (p != proposals_.end()) proposals.push_back(proposal_to_json(p->second, true));
    }
    nlohmann::json snapshot = {
        {"schema", 1},
        {"journal_seq", journal_seq_},
        {"mission", mission_to_json(it->second)},
        {"proposals", proposals},
    };
    const std::filesystem::path path =
            std::filesystem::u8path(snapshot_dir_) / (mission_id + ".json");
    std::ofstream out(path, std::ios::trunc | std::ios::binary);
    if (!out) {
        error = "cannot open argus snapshot for write: " + path.u8string();
        return false;
    }
    out << snapshot.dump(2);
    out.flush();
    if (!out) {
        error = "cannot write argus snapshot: " + path.u8string();
        return false;
    }
    return true;
}

void runtime::append_receipt(const journal_record & record) {
    nlohmann::json payload = {
        {"mission_id", record.mission_id},
        {"role", record.role},
        {"type", record.type},
    };
    for (const char * key : {"proposal_id", "artifact_id", "kind", "name", "reason", "stop_reason",
            "bound", "state", "action", "tokens_used", "content_sha256", "government_id", "run_id",
            "parent_id", "root_id", "depth"}) {
        if (!record.payload.contains(key)) continue;
        const auto & value = record.payload.at(key);
        if (value.is_string()) payload[key] = clip(value.get<std::string>(), 512);
        else if (value.is_number() || value.is_boolean()) payload[key] = value;
    }
    try {
        receipts_.append_event(record.mission_id.empty() ? std::string("argus") : record.mission_id,
                "argus." + record.type, record.at_unix_ms, payload);
    } catch (const std::exception & ex) {
        last_error_ = std::string("argus receipt append failed: ") + ex.what();
    }
}

bool runtime::seed_presets_locked(std::string & error) {
    if (presets_seeded_) return true;
    const int64_t now = clock_ ? clock_() : now_unix_ms();
    for (auto & preset : preset_governments()) {
        preset.created_unix_ms = now;
        preset.updated_unix_ms = now;
        if (!append_and_apply("government_created", "", role::manager,
                {{"government", government_to_json(preset)}}, error)) {
            return false;
        }
    }
    return append_and_apply("government_presets_seeded", "", role::manager,
            {{"presets", {"council", "triumvirate", "autocracy"}}}, error);
}

void runtime::reconcile_runs_locked() {
    std::vector<std::string> interrupted;
    for (const auto & entry : runs_) {
        if (!run_state_terminal(entry.second.state)) interrupted.push_back(entry.first);
    }
    for (const auto & id : interrupted) {
        // A mission cannot outlive the run that opened it: abort its open
        // missions before closing the run, so a restart never leaves a
        // permanently "running" mission (and a trigger owner blocked on it).
        std::vector<std::string> open_missions;
        for (const auto & entry : missions_) {
            if (entry.second.run_id == id && !mission_state_terminal(entry.second.state)) {
                open_missions.push_back(entry.first);
            }
        }
        for (const auto & mission_id : open_missions) {
            std::string mission_error;
            append_and_apply("mission_aborted", mission_id, role::manager,
                    {{"mission_id", mission_id},
                     {"reason", "runtime restarted while the run was active"},
                     {"finished_unix_ms", clock_ ? clock_() : now_unix_ms()}}, mission_error);
        }
        std::string error;
        append_and_apply("run_finished", id, role::manager,
                {{"run_id", id}, {"state", run_state_name(run_state::aborted)},
                 {"stop_reason", "runtime restarted while the run was active"},
                 {"main_unloaded", runs_.at(id).main_unloaded},
                 {"main_restored", false},
                 {"main_error", std::string("restore not attempted after a restart")},
                 {"finished_unix_ms", clock_ ? clock_() : now_unix_ms()}}, error);
    }
}

bool runtime::append_unlocked(const std::string & type, const std::string & mission_id, role actor,
        const nlohmann::json & payload, std::string & error) {
    std::lock_guard<std::mutex> lock(mutex_);
    return append_and_apply(type, mission_id, actor, payload, error);
}

bool runtime::abort_requested_unlocked(const std::string & run_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    return abort_requests_.count(run_id) != 0;
}

// ---------------------------------------------------------------------------
// Capability refusals
// ---------------------------------------------------------------------------

void runtime::record_refusal(role actor, const std::string & action, const std::string & reason) {
    std::string error;
    if (!append_and_apply("action_refused", "", actor,
            {{"action", action}, {"role", role_name(actor)}, {"reason", reason}}, error) && last_error_.empty()) {
        last_error_ = error;
    }
}

action_result runtime::refused_result(role actor, const std::string & action, const capability & cap) const {
    action_result result;
    result.ok = false;
    result.refused = true;
    result.reason = cap.reason.empty()
            ? std::string("role ") + role_name(actor) + " cannot perform " + action
            : cap.reason;
    return result;
}

// ---------------------------------------------------------------------------
// Mission lifecycle
// ---------------------------------------------------------------------------

action_result runtime::start_mission(role actor, const std::string & goal, const budgets & bounds,
        const std::string & run_id, const nlohmann::json & round_table) {
    std::lock_guard<std::mutex> lock(mutex_);
    action_result result;
    if (!open_) { result.refused = true; result.reason = "argus runtime is not open"; return result; }
    const auto cap = check_capability(actor, "mission.start");
    if (!cap.allowed) {
        record_refusal(actor, "mission.start", cap.reason);
        return refused_result(actor, "mission.start", cap);
    }
    const std::string trimmed_goal = trim_ascii(goal);
    if (trimmed_goal.empty()) {
        result.refused = true;
        result.reason = "goal is required";
        return result;
    }
    std::string budgets_error;
    budgets validated = bounds;
    if (!budgets_from_json(budgets_to_json(bounds), validated, budgets_error)) {
        result.refused = true;
        result.reason = budgets_error;
        return result;
    }
    // Trigger reservations carry a unique durable launch identity. Reopening
    // that exact launch returns its real mission, including a terminal state,
    // rather than appending another mission_started record. Sweep run IDs
    // intentionally retain their existing one-to-many semantics.
    if (run_id.rfind("trigger-dispatch:", 0) == 0) {
        for (const auto & entry : missions_) {
            const auto & existing = entry.second;
            if (existing.run_id != run_id) continue;
            if (existing.goal != trimmed_goal || budgets_to_json(existing.bounds) != budgets_to_json(validated)) {
                result.refused = true; result.reason = "trigger dispatch identity already binds a different mission"; return result;
            }
            result.ok = true; result.mission_id = existing.id; result.state = existing.state; return result;
        }
    }
    const int64_t now = clock_ ? clock_() : now_unix_ms();
    const std::string mission_id = "mission-" + std::to_string(journal_seq_ + 1);
    nlohmann::json payload = {
        {"mission_id", mission_id},
        {"goal", trimmed_goal},
        {"budgets", budgets_to_json(validated)},
        {"created_unix_ms", now},
        {"started_unix_ms", now},
        {"run_id", run_id},
        {"round_table", round_table},
        {"tree", tree_budgets_to_json(tree_budgets_)},
    };
    std::string error;
    if (!append_and_apply("mission_started", mission_id, actor, payload, error)) {
        result.refused = true;
        result.reason = error;
        return result;
    }
    result.ok = true;
    result.mission_id = mission_id;
    result.root_id = mission_id;
    result.state = mission_state::running;
    return result;
}

bool runtime::commit_round_table(const std::string & mission_id, const nlohmann::json & state,
        const std::optional<step_record> & step, bool complete, std::string & error) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = missions_.find(mission_id);
    if (!open_ || it == missions_.end()) { error = "unknown mission"; return false; }
    if (mission_state_terminal(it->second.state)) { error = "mission is already finished"; return false; }
    if (!state.is_object() || state.value("schema", 0) != 1) { error = "invalid Round Table state"; return false; }
    if (complete) {
        if (state.value("phase", std::string()) != "complete" ||
                !state.contains("models") || !state.at("models").is_array() || state.at("models").empty() ||
                !state.contains("criteria") || !state.at("criteria").is_array() || state.at("criteria").empty() ||
                !state.contains("members") || !state.at("members").is_array() ||
                state.at("members").size() != state.at("models").size() ||
                state.value("member_index", size_t(0)) != state.at("models").size() ||
                state.value("review_index", size_t(0)) != state.at("models").size()) {
            error = "Round Table execution and reviews are incomplete"; return false;
        }
        for (size_t i = 0; i < state.at("members").size(); ++i) {
            const auto & member = state.at("members").at(i);
            if (!member.is_object() || member.value("status", std::string()) != "completed" ||
                    !member.contains("model") || member.at("model") != state.at("models").at(i) ||
                    !member.contains("response") || !member.at("response").is_string() ||
                    member.at("response").get<std::string>().empty() ||
                    !member.contains("review") || !member.at("review").is_object() ||
                    !member.at("review").contains("verdicts") || !member.at("review").at("verdicts").is_array()) {
                error = "Round Table member evidence is incomplete"; return false;
            }
            std::set<std::string> seen;
            for (const auto & verdict : member.at("review").at("verdicts")) {
                if (!verdict.is_object() || verdict.value("verdict", std::string()) != "pass" ||
                        !verdict.contains("id") || !verdict.at("id").is_string() ||
                        !verdict.contains("evidence") || !verdict.at("evidence").is_string() ||
                        verdict.at("evidence").get<std::string>().find_first_not_of(" \t\r\n") == std::string::npos ||
                        !seen.insert(verdict.at("id").get<std::string>()).second) {
                    error = "Round Table review is not verified"; return false;
                }
            }
            if (seen.size() != state.at("criteria").size()) { error = "Round Table review omits criteria"; return false; }
            for (size_t n = 0; n < state.at("criteria").size(); ++n)
                if (!seen.count("c" + std::to_string(n + 1))) { error = "unknown Round Table criterion"; return false; }
        }
    }
    if (complete && (!completion_gate_ || !completion_gate_(mission_id, error))) {
        if (error.empty()) error = "mission completion requires a verified definition of done";
        return false;
    }
    auto next_state = state;
    // Preserve concurrent control state (pause/resume) owned by pause_round_table().
    if (it->second.round_table.is_object() && it->second.round_table.contains("paused")) {
        next_state["paused"] = it->second.round_table.at("paused");
    }
    nlohmann::json payload = {{"mission_id", mission_id}, {"round_table", std::move(next_state)}, {"complete", complete}};
    if (step) {
        auto recorded = *step;
        recorded.index = static_cast<int>(it->second.steps.size());
        recorded.at_unix_ms = clock_ ? clock_() : now_unix_ms();
        payload["step"] = step_to_json(recorded);
    }
    return append_and_apply("mission_round_table", mission_id, role::manager, payload, error);
}

bool runtime::commit_native_completed(const std::string & mission_id, const nlohmann::json & state, std::string & error) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = missions_.find(mission_id);
    if (!open_ || it == missions_.end()) { error = "unknown mission"; return false; }
    if (mission_state_terminal(it->second.state)) { error = "mission is already finished"; return false; }
    if (!state.is_object() || state.value("schema", 0) != 1) { error = "invalid native mission state"; return false; }
    nlohmann::json payload = {{"mission_id", mission_id}, {"round_table", state}, {"complete", true}};
    return append_and_apply("mission_round_table", mission_id, role::manager, payload, error);
}

bool runtime::pause_round_table(role actor, const std::string & mission_id, bool paused, std::string & error) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (actor != role::manager) { error = "only the manager may pause or resume a mission"; return false; }
    const auto it = missions_.find(mission_id);
    if (!open_ || it == missions_.end() || mission_state_terminal(it->second.state)) {
        error = "mission is missing or already finished"; return false;
    }
    auto state = it->second.round_table;
    if (!state.is_object() || state.empty()) { error = "this mission has no selected Round Table"; return false; }
    state["paused"] = paused;
    if (!paused) state["error"] = "";
    return append_and_apply("mission_round_table", mission_id, actor,
            {{"mission_id", mission_id}, {"round_table", state}, {"complete", false}}, error);
}


action_result runtime::spawn_mission(role actor, const std::string & parent_id, const std::string & goal,
        const budgets & bounds, const std::string & requested_id,
        const std::optional<tree_budgets> & narrow) {
    std::lock_guard<std::mutex> lock(mutex_);
    return spawn_mission_locked(actor, parent_id, goal, bounds, requested_id, narrow);
}

action_result runtime::spawn_mission_json(role actor, const std::string & parent_id,
        const nlohmann::json & value) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto refusal = [](const std::string & reason) {
        action_result out;
        out.refused = true;
        out.reason = reason;
        return out;
    };
    if (!value.is_object()) return refusal("mission must be a JSON object");
    static const char * allowed[] = {"parent_id", "mission_id", "id", "goal", "budgets", "tree"};
    for (auto it = value.begin(); it != value.end(); ++it) {
        if (std::find_if(std::begin(allowed), std::end(allowed),
                [&](const char * key) { return it.key() == key; }) == std::end(allowed)) {
            return refusal("unknown mission field: " + it.key());
        }
    }
    std::string parent = parent_id;
    if (value.contains("parent_id")) {
        // Validated even when the caller already passed one explicitly.
        if (!value.at("parent_id").is_string()) return refusal("parent_id must be a string");
        if (parent.empty()) parent = value.at("parent_id").get<std::string>();
    }
    if (parent.empty()) return refusal("parent_id is required");
    if (!value.contains("goal") || !value.at("goal").is_string()) return refusal("goal must be a string");
    const std::string goal = value.at("goal").get<std::string>();
    std::string requested_id;
    if (value.contains("mission_id")) {
        if (!value.at("mission_id").is_string()) return refusal("mission_id must be a string");
        requested_id = value.at("mission_id").get<std::string>();
    } else if (value.contains("id")) {
        if (!value.at("id").is_string()) return refusal("id must be a string");
        requested_id = value.at("id").get<std::string>();
    }
    // A child inherits its parent's budgets unless the request overrides them.
    budgets bounds;
    const auto parent_it = missions_.find(parent);
    if (parent_it != missions_.end()) bounds = parent_it->second.bounds;
    if (value.contains("budgets")) {
        std::string budgets_error;
        if (!budgets_from_json(value.at("budgets"), bounds, budgets_error)) return refusal(budgets_error);
    }
    std::optional<tree_budgets> narrow;
    if (value.contains("tree")) {
        tree_budgets parsed_tree;
        std::string tree_error;
        if (!tree_budgets_from_json(value.at("tree"), parsed_tree, tree_error)) return refusal(tree_error);
        narrow = parsed_tree;
    }
    return spawn_mission_locked(actor, parent, goal, bounds, requested_id, narrow);
}

action_result runtime::spawn_mission_locked(role actor, const std::string & parent_id,
        const std::string & goal, const budgets & bounds, const std::string & requested_id,
        const std::optional<tree_budgets> & narrow) {
    action_result result;
    result.parent_id = parent_id;
    if (!open_) { result.refused = true; result.reason = "argus runtime is not open"; return result; }
    const auto cap = check_capability(actor, "mission.spawn");
    if (!cap.allowed) {
        record_refusal(actor, "mission.spawn", cap.reason);
        return refused_result(actor, "mission.spawn", cap);
    }
    const auto parent_it = missions_.find(parent_id);
    if (parent_it == missions_.end()) {
        result.refused = true;
        result.reason = "unknown parent mission: " + parent_id;
        return result;
    }
    const mission & parent = parent_it->second;
    result.root_id = parent.root_id.empty() ? parent.id : parent.root_id;
    result.depth = parent.depth;
    result.mission_id = parent_id;
    result.state = parent.state;
    if (mission_state_terminal(parent.state)) {
        result.refused = true;
        result.reason = std::string("parent mission is already finished (") +
                mission_state_name(parent.state) + ")";
        return result;
    }
    const std::string trimmed_goal = trim_ascii(goal);
    if (trimmed_goal.empty()) {
        result.refused = true;
        result.reason = "goal is required";
        return result;
    }
    std::string budgets_error;
    budgets validated = bounds;
    if (!budgets_from_json(budgets_to_json(bounds), validated, budgets_error)) {
        result.refused = true;
        result.reason = budgets_error;
        return result;
    }
    const std::string id = trim_ascii(requested_id);
    if (id.size() > 128) {
        result.refused = true;
        result.reason = "mission id is bounded to 128 bytes";
        return result;
    }
    std::vector<std::string> ancestors;
    if (!ancestor_chain_locked(parent_id, ancestors)) {
        result.refused = true;
        result.reason = "submission chain is broken or cyclic; refusing to spawn";
        return result;
    }
    const int depth = parent.depth + 1;
    const auto root_it = missions_.find(result.root_id);
    if (root_it == missions_.end()) {
        result.refused = true;
        result.reason = "submission root is missing; refusing to spawn";
        return result;
    }
    const tree_budgets tree = root_it->second.tree;
    const std::string goal_key = normalize_goal(trimmed_goal);
    auto refuse = [&](const std::string & bound, const std::string & reason) {
        result.ok = false;
        result.refused = true;
        result.reason = reason;
        std::string error;
        append_and_apply("mission_spawn_refused", parent_id, actor,
                {{"parent_id", parent_id}, {"requested_id", id},
                 {"goal", clip(trimmed_goal, 512)}, {"bound", bound},
                 {"reason", clip(reason, 512)},
                 {"at_unix_ms", clock_ ? clock_() : now_unix_ms()}}, error);
        return result;
    };
    if (depth > tree.max_depth) {
        return refuse("max_depth", "max_depth reached (" + std::to_string(tree.max_depth) +
                "): mission " + parent_id + " cannot spawn a deeper sub-mission");
    }
    // Cycle detection by id and by normalized goal, against the parent and
    // every ancestor (a mission can never spawn itself).
    if (!id.empty() && id == parent_id) {
        return refuse("cycle_id", "cycle refused: mission id " + id + " is the parent itself");
    }
    if (!goal_key.empty() && normalize_goal(parent.goal) == goal_key) {
        return refuse("cycle_goal", "cycle refused: the goal repeats the parent mission");
    }
    for (const auto & ancestor_id : ancestors) {
        if (!id.empty() && id == ancestor_id) {
            return refuse("cycle_id", "cycle refused: mission id " + id + " is an ancestor");
        }
        const auto ancestor = missions_.find(ancestor_id);
        if (ancestor == missions_.end()) {
            return refuse("broken_chain", "submission chain is broken at " + ancestor_id);
        }
        if (!goal_key.empty() && normalize_goal(ancestor->second.goal) == goal_key) {
            return refuse("cycle_goal", "cycle refused: the goal repeats ancestor " + ancestor_id);
        }
    }
    // Any other live id is a duplicate, not a cycle.
    if (!id.empty() && missions_.count(id)) {
        result.refused = true;
        result.reason = "duplicate mission id: " + id;
        return result;
    }
    // A child may narrow the root's tree budget, never widen it. The narrowed
    // budget governs the new mission itself and everything below it.
    tree_budgets effective = tree;
    if (narrow) {
        effective.max_depth         = std::min(effective.max_depth, narrow->max_depth);
        effective.max_missions      = std::min(effective.max_missions, narrow->max_missions);
        effective.max_total_steps   = narrower_cap(effective.max_total_steps, narrow->max_total_steps);
        effective.max_total_tokens  = narrower_cap(effective.max_total_tokens, narrow->max_total_tokens);
        effective.max_total_wall_ms = narrower_cap(effective.max_total_wall_ms, narrow->max_total_wall_ms);
    }
    if (depth > effective.max_depth) {
        return refuse("max_depth", "max_depth reached (" + std::to_string(effective.max_depth) +
                "): the requested tree budget does not admit depth " + std::to_string(depth));
    }
    const tree_usage usage = tree_usage_locked(result.root_id);
    const int64_t now = clock_ ? clock_() : now_unix_ms();
    if (usage.missions + 1 > tree.max_missions) {
        return refuse("max_missions", "tree max_missions exhausted (" +
                std::to_string(usage.missions) + "/" + std::to_string(tree.max_missions) + ")");
    }
    if (tree.max_total_steps > 0 && usage.steps >= tree.max_total_steps) {
        return refuse("max_total_steps", "tree max_total_steps exhausted (" +
                std::to_string(usage.steps) + "/" + std::to_string(tree.max_total_steps) + ")");
    }
    if (tree.max_total_tokens > 0 && usage.tokens >= tree.max_total_tokens) {
        return refuse("max_total_tokens", "tree max_total_tokens exhausted (" +
                std::to_string(usage.tokens) + "/" + std::to_string(tree.max_total_tokens) + ")");
    }
    if (tree.max_total_wall_ms > 0 && root_it->second.started_unix_ms > 0 &&
            now - root_it->second.started_unix_ms > tree.max_total_wall_ms) {
        return refuse("max_total_wall_ms", "tree max_total_wall_ms exhausted");
    }
    const std::string mission_id = id.empty()
            ? "mission-" + std::to_string(journal_seq_ + 1) : id;
    std::string error;
    if (!append_and_apply("mission_spawned", mission_id, actor,
            {{"mission_id", mission_id}, {"parent_id", parent_id},
             {"root_id", result.root_id}, {"depth", depth},
             {"goal", trimmed_goal}, {"budgets", budgets_to_json(validated)},
             {"tree", tree_budgets_to_json(effective)},
             {"created_unix_ms", now}, {"started_unix_ms", now}}, error)) {
        result.refused = true;
        result.reason = error;
        return result;
    }
    result.ok = true;
    result.mission_id = mission_id;
    result.parent_id = parent_id;
    result.root_id = result.root_id;
    result.depth = depth;
    result.state = mission_state::running;
    return result;
}

action_result runtime::promote_mission(role actor, const std::string & mission_id,
        const std::string & summary) {
    std::lock_guard<std::mutex> lock(mutex_);
    action_result result;
    result.mission_id = mission_id;
    if (!open_) { result.refused = true; result.reason = "argus runtime is not open"; return result; }
    const auto cap = check_capability(actor, "mission.promote");
    if (!cap.allowed) {
        record_refusal(actor, "mission.promote", cap.reason);
        return refused_result(actor, "mission.promote", cap);
    }
    const auto it = missions_.find(mission_id);
    if (it == missions_.end()) { result.refused = true; result.reason = "unknown mission: " + mission_id; return result; }
    const mission & target = it->second;
    result.parent_id = target.parent_id;
    result.root_id = target.root_id;
    result.depth = target.depth;
    result.state = target.state;
    if (target.parent_id.empty()) {
        result.refused = true;
        result.reason = "a root mission has no parent to promote into";
        return result;
    }
    if (!mission_state_terminal(target.state)) {
        result.refused = true;
        result.reason = "mission is not finished yet (" + std::string(mission_state_name(target.state)) + ")";
        return result;
    }
    if (!target.returned) {
        result.refused = true;
        result.reason = "mission has not returned to its parent yet";
        return result;
    }
    if (target.promoted) {
        result.refused = true;
        result.reason = "mission result is already promoted";
        return result;
    }
    const std::string bounded_summary = clip(trim_ascii(summary), 1024);
    std::string error;
    if (!append_and_apply("mission_promoted", mission_id, actor,
            {{"mission_id", mission_id}, {"parent_id", target.parent_id},
             {"root_id", target.root_id}, {"summary", bounded_summary},
             {"promoted_unix_ms", clock_ ? clock_() : now_unix_ms()}}, error)) {
        result.refused = true;
        result.reason = error;
        return result;
    }
    result.ok = true;
    result.state = missions_.at(mission_id).state;
    return result;
}

action_result runtime::abort_mission(role actor, const std::string & mission_id, const std::string & reason) {
    std::lock_guard<std::mutex> lock(mutex_);
    action_result result;
    if (!open_) { result.refused = true; result.reason = "argus runtime is not open"; return result; }
    const auto cap = check_capability(actor, "mission.abort");
    if (!cap.allowed) {
        record_refusal(actor, "mission.abort", cap.reason);
        return refused_result(actor, "mission.abort", cap);
    }
    const auto it = missions_.find(mission_id);
    if (it == missions_.end()) { result.refused = true; result.reason = "unknown mission: " + mission_id; return result; }
    if (mission_state_terminal(it->second.state)) {
        result.refused = true;
        result.reason = std::string("mission is already finished (") + mission_state_name(it->second.state) + ")";
        return result;
    }
    const std::string bounded_reason = clip(trim_ascii(reason), 512);
    if (bounded_reason.empty()) { result.refused = true; result.reason = "abort reason is required"; return result; }
    const int64_t now = clock_ ? clock_() : now_unix_ms();
    std::string error;
    if (!append_and_apply("mission_aborted", mission_id, actor,
            {{"mission_id", mission_id}, {"reason", bounded_reason}, {"finished_unix_ms", now}}, error)) {
        result.refused = true;
        result.reason = error;
        return result;
    }
    finish_submission_locked(mission_id);
    result.ok = true;
    result.mission_id = mission_id;
    result.state = mission_state::aborted;
    return result;
}

action_result runtime::finish_trigger_mission(const std::string & mission_id, const std::string & dispatch_id,
        const std::string & receipt_source, const std::string & worker_state, const std::string & reason, int64_t tokens) {
    const std::lock_guard<std::mutex> lock(mutex_);
    action_result result;
    result.mission_id = mission_id;
    const auto it = missions_.find(mission_id);
    if (!open_ || it == missions_.end() || it->second.run_id != "trigger-dispatch:" + dispatch_id ||
            receipt_source.rfind("aux-", 0) != 0 || tokens < 0 ||
            (worker_state != "completed" && worker_state != "failed" && worker_state != "bounded" &&
             worker_state != "cancelled" && worker_state != "uncertain")) {
        result.refused = true;
        result.reason = "invalid trigger worker receipt or mission binding";
        return result;
    }
    result.state = it->second.state;
    if (mission_state_terminal(it->second.state)) {
        // No terminal state is overwritten, including an operator abort.
        if (!it->second.steps.empty() && it->second.steps.back().action == "trigger_worker_receipt" &&
                it->second.steps.back().output == receipt_source) result.ok = true;
        else { result.refused = true; result.reason = "mission already terminal"; }
        finish_submission_locked(mission_id);
        return result;
    }
    std::string state = worker_state;
    std::string detail = reason;
    if (state == "completed" && it->second.bounds.max_tokens > 0 && tokens > it->second.bounds.max_tokens) {
        state = "bounded";
        detail = "trigger worker exceeded mission token budget";
    }
    if (state == "completed" && completion_gate_) {
        std::string gate_reason;
        if (!completion_gate_(mission_id, gate_reason)) {
            state = "bounded";
            detail = "definition-of-done gate: " + gate_reason;
        }
    }
    // This row links to the full, exact worker receipt rather than clipping
    // its model output, tool call inputs or tool results into Argus metadata.
    step_record step;
    step.index = static_cast<int>(it->second.steps.size());
    step.actor = role::manager;
    step.action = "trigger_worker_receipt";
    step.output = receipt_source;
    step.tokens = tokens;
    step.ok = state == "completed";
    step.error = step.ok ? std::string() : clip(detail, 512);
    step.at_unix_ms = clock_ ? clock_() : now_unix_ms();
    std::string error;
    if (!append_and_apply("trigger_worker_finished", mission_id, role::manager,
            {{"mission_id", mission_id}, {"state", state}, {"reason", clip(detail, 512)},
             {"step", step_to_json(step)}, {"tokens_used", tokens}, {"finished_unix_ms", step.at_unix_ms}}, error)) {
        result.refused = true;
        result.reason = error;
        return result;
    }
    finish_submission_locked(mission_id);
    result.ok = true;
    result.state = it->second.state;
    return result;
}

action_result runtime::step(role actor, const std::string & mission_id, const std::string & tool,
        const nlohmann::json & args) {
    std::unique_lock<std::mutex> lock(mutex_);
    action_result result;
    result.mission_id = mission_id;
    if (!open_) { result.refused = true; result.reason = "argus runtime is not open"; return result; }
    const auto cap = check_capability(actor, "mission.step");
    if (!cap.allowed) {
        record_refusal(actor, "mission.step", cap.reason);
        return refused_result(actor, "mission.step", cap);
    }
    auto it = missions_.find(mission_id);
    if (it == missions_.end()) { result.refused = true; result.reason = "unknown mission: " + mission_id; return result; }
    if (it->second.round_table.is_object() && it->second.round_table.value("schema", 0) == 1) {
        result.refused = true; result.reason = "Round Table missions are executed by the workflow worker"; return result;
    }
    if (it->second.run_id.rfind("trigger-dispatch:", 0) == 0) {
        result.refused = true;
        result.state = it->second.state;
        result.reason = "triggered mission steps are owned by the autonomous CPU worker";
        return result;
    }
    if (it->second.state != mission_state::running) {
        result.refused = true;
        result.state = it->second.state;
        result.reason = std::string("mission is not running (") + mission_state_name(it->second.state) + ")";
        return result;
    }
    const budgets bounds = it->second.bounds;
    if (!bounds.tool_allowed(tool)) {
        result.refused = true;
        result.state = it->second.state;
        result.reason = "tool " + tool + " is not in the mission allow-list";
        return result;
    }

    auto hit_bound = [&](const std::string & bound, const std::string & reason) {
        const int64_t now = clock_ ? clock_() : now_unix_ms();
        std::string error;
        if (!append_and_apply("mission_bounded", mission_id, role::manager,
                {{"mission_id", mission_id}, {"bound", bound}, {"reason", reason},
                 {"state", "bounded"}, {"finished_unix_ms", now}}, error)) {
            result.reason = error;
        } else {
            result.reason = reason;
            // A bounded sub-mission returns to its parent exactly once.
            finish_submission_locked(mission_id);
        }
        result.ok = false;
        result.refused = false;
        result.state = mission_state::bounded;
    };

    // A sub-mission never outlives its parent, and the root tree budget bounds
    // the whole forest even when every mission still has its own room.
    if (!it->second.parent_id.empty()) {
        const auto parent = missions_.find(it->second.parent_id);
        if (parent == missions_.end()) { hit_bound("parent", "parent mission is missing"); return result; }
        if (mission_state_terminal(parent->second.state)) {
            hit_bound("parent", "parent mission is no longer running");
            return result;
        }
    }
    const std::string tree_reason = tree_bound_locked(it->second);
    if (!tree_reason.empty()) { hit_bound("tree_budget", tree_reason); return result; }
    if (bounds.max_steps > 0 && static_cast<int>(it->second.steps.size()) >= bounds.max_steps) {
        hit_bound("max_steps", "max_steps reached (" + std::to_string(bounds.max_steps) + ")");
        return result;
    }
    const int64_t now = clock_ ? clock_() : now_unix_ms();
    const int64_t elapsed = now - it->second.started_unix_ms;
    if (bounds.max_wall_ms > 0 && elapsed > bounds.max_wall_ms) {
        hit_bound("max_wall_ms", "max_wall_ms exceeded (" + std::to_string(elapsed) +
                " > " + std::to_string(bounds.max_wall_ms) + ")");
        return result;
    }
    if (bounds.max_tokens > 0 && it->second.tokens_used >= bounds.max_tokens) {
        hit_bound("max_tokens", "max_tokens reached (" + std::to_string(bounds.max_tokens) + ")");
        return result;
    }
    if (!reason_) {
        result.refused = true;
        result.state = it->second.state;
        result.reason = "no reasoning backend is installed";
        return result;
    }

    std::vector<steer_note> drained_notes;
    std::string steer_block;
    if (!it->second.steering_queue.empty()) {
        drained_notes.swap(it->second.steering_queue);
        const int next_idx = static_cast<int>(it->second.steps.size());
        const int64_t steer_now = clock_ ? clock_() : now_unix_ms();
        steer_block = "\nUser steering notes (apply without resetting mission):";
        for (auto & sn : drained_notes) {
            sn.applied_unix_ms = steer_now;
            sn.applied_at_step = next_idx;
            steer_block += "\n- [" + sn.source + " " + sn.note_id + "] " + sn.text;
        }
    }
    const std::string prompt = "Argus engineer step. Mission goal: " + it->second.goal +
            steer_block +
            "\nTool: " + tool + "\nArguments: " + args.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) +
            "\nReturn one short execution note.";
    std::string output;
    std::string error;
    int64_t tokens = 0;
    const auto reason = reason_;
    const auto expected_steps = it->second.steps.size();
    lock.unlock();
    bool reason_ok = false;
    try { reason_ok = reason(role::engineer, prompt, output, tokens, error); }
    catch (const std::exception & e) { error = e.what(); }
    catch (...) { error = "reasoning backend threw"; }
    lock.lock();
    auto requeue_front = [&](mission & m, size_t from_idx) {
        if (from_idx >= drained_notes.size()) return;
        for (size_t k = from_idx; k < drained_notes.size(); ++k) {
            drained_notes[k].applied = false;
            drained_notes[k].applied_unix_ms = 0;
            drained_notes[k].applied_at_step = -1;
        }
        m.steering_queue.insert(m.steering_queue.begin(),
            drained_notes.begin() + static_cast<std::ptrdiff_t>(from_idx),
            drained_notes.end());
    };
    it = missions_.find(mission_id);
    if (!open_ || it == missions_.end() || it->second.state != mission_state::running ||
            it->second.steps.size() != expected_steps) {
        if (it != missions_.end()) requeue_front(it->second, 0);
        result.refused = true;
        result.reason = "mission changed while its delegated reasoning ran; result not committed";
        return result;
    }
    if (!reason_ok) {
        requeue_front(it->second, 0);
        result.refused = true;
        result.state = it->second.state;
        result.reason = "engineer reasoning failed: " + (error.empty() ? std::string("backend unavailable") : error);
        return result;
    }
    if (!drained_notes.empty()) {
        for (size_t i = 0; i < drained_notes.size(); ++i) {
            auto & sn = drained_notes[i];
            sn.applied = true;
            std::string serror;
            if (!append_and_apply("mission_steered", mission_id, role::manager,
                    {{"mission_id", mission_id}, {"note_id", sn.note_id}, {"target", sn.target},
                     {"text", sn.text}, {"source", sn.source}, {"queued_unix_ms", sn.queued_unix_ms},
                     {"applied_unix_ms", sn.applied_unix_ms}, {"applied_at_step", sn.applied_at_step}}, serror)) {
                auto mit = missions_.find(mission_id);
                if (mit != missions_.end()) requeue_front(mit->second, i);
                result.refused = true;
                result.state = (mit != missions_.end()) ? mit->second.state : mission_state::running;
                result.reason = serror.empty() ? "failed to persist mission steering note" : serror;
                return result;
            }
        }
        it = missions_.find(mission_id);
        if (it == missions_.end()) {
            result.refused = true;
            result.reason = "mission disappeared while committing steering notes";
            return result;
        }
    }
    if (tokens < 0) tokens = 0;
    step_record record;
    record.index = static_cast<int>(it->second.steps.size());
    record.actor = role::engineer;
    record.action = "step";
    record.tool = tool;
    record.input = prompt;
    record.output = output; // journal archives full text; display clipping only
    record.tokens = tokens;
    record.at_unix_ms = now;
    const int64_t tokens_after = it->second.tokens_used + tokens;
    if (!append_and_apply("mission_step", mission_id, actor,
            {{"mission_id", mission_id}, {"step", step_to_json(record)}, {"tokens_used", tokens_after}}, error)) {
        result.refused = true;
        result.reason = error;
        return result;
    }
    result.ok = true;
    result.state = mission_state::running;
    if (bounds.max_tokens > 0 && tokens_after > bounds.max_tokens) {
        hit_bound("max_tokens", "max_tokens exceeded (" + std::to_string(tokens_after) +
                " > " + std::to_string(bounds.max_tokens) + ")");
    } else {
        const std::string tree_after = tree_bound_locked(missions_.at(mission_id), false);
        if (!tree_after.empty()) hit_bound("tree_budget", tree_after);
    }
    return result;
}


nlohmann::json runtime::steer_mission(const std::string & mission_id, const std::string & text,
        const std::string & source) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!open_) return {{"ok", false}, {"error", "argus runtime is not open"}};
    auto it = missions_.find(mission_id);
    if (it == missions_.end()) return {{"ok", false}, {"error", "unknown mission: " + mission_id}};
    if (it->second.round_table.is_object() && it->second.round_table.value("schema", 0) == 1) {
        return {{"ok", false}, {"error", "Round Table workflow missions do not support step steering"}};
    }
    if (it->second.run_id.rfind("trigger-dispatch:", 0) == 0) {
        return {{"ok", false}, {"error", "triggered mission steps are owned by the autonomous CPU worker"}};
    }
    if (mission_state_terminal(it->second.state)) {
        return {{"ok", false}, {"error", std::string("mission is already terminal (") + mission_state_name(it->second.state) + ")"}};
    }
    if (source != "voice" && source != "text") {
        return {{"ok", false}, {"error", "source must be voice or text"}};
    }
    if (trim_ascii(text).empty()) {
        return {{"ok", false}, {"error", "steering text is required"}};
    }
    if (text.size() > kMaxSteerTextBytes) {
        return {{"ok", false}, {"error", "steering text exceeds 16384 byte limit"}};
    }
    if (it->second.steering_queue.size() >= kMaxSteerQueueDepth) {
        return {{"ok", false}, {"error", "steering queue is full (max 64 notes)"}};
    }
    steer_note note;
    const int64_t now = clock_ ? clock_() : now_unix_ms();
    const uint64_t serial = ++g_argus_steer_serial;
    note.note_id = "steer-" + std::to_string(now) + "-" + std::to_string(serial);
    note.mission_id = mission_id;
    note.target = "argus";
    note.text = text;
    note.source = source;
    note.queued_unix_ms = now;
    it->second.steering_queue.push_back(note);
    std::string snap_err;
    if (!write_snapshot(mission_id, snap_err)) {
        it->second.steering_queue.pop_back();
        return {{"ok", false}, {"error", "failed to persist steering note: " + snap_err}};
    }
    return {{"ok", true}, {"note_id", note.note_id}, {"mission_id", mission_id}, {"target", "argus"},
            {"state", "queued"}, {"source", note.source}, {"queued_unix_ms", now},
            {"queue_depth", it->second.steering_queue.size()}};
}

nlohmann::json runtime::steer_status(const std::string & mission_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!open_) return {{"ok", false}, {"error", "argus runtime is not open"}};
    auto it = missions_.find(mission_id);
    if (it == missions_.end()) return {{"ok", false}, {"error", "unknown mission: " + mission_id}};
    nlohmann::json q = nlohmann::json::array(), a = nlohmann::json::array();
    for (const auto & n : it->second.steering_queue)
        q.push_back({{"note_id", n.note_id}, {"text", n.text}, {"source", n.source}, {"queued_unix_ms", n.queued_unix_ms}, {"state", "queued"}});
    for (const auto & n : it->second.steering_applied)
        a.push_back({{"note_id", n.note_id}, {"text", n.text}, {"source", n.source}, {"queued_unix_ms", n.queued_unix_ms},
                     {"applied_unix_ms", n.applied_unix_ms}, {"applied_at_step", n.applied_at_step}, {"state", "applied"}});
    return {{"ok", true}, {"mission_id", mission_id}, {"target", "argus"}, {"queued", std::move(q)}, {"applied", std::move(a)}};
}

// ---------------------------------------------------------------------------
// Admission pipeline
// ---------------------------------------------------------------------------

namespace {

std::string check_schema(const proposal & candidate, size_t max_artifact_bytes) {
    const auto & content = candidate.content;
    if (!content.is_object()) return "content must be an object";
    if (candidate.name.empty()) return "name is required";
    if (candidate.name.size() > 128) return "name is bounded to 128 bytes";
    if (candidate.name.size() >= 5 &&
            lower_ascii(candidate.name.substr(candidate.name.size() - 5)) == ".gguf") {
        return "model weights are outside Argus scope (state and policy only)";
    }
    for (const char * key : {"weights", "model_weights", "tensor_data", "lora_weights", "gguf_data"}) {
        if (content.contains(key)) return std::string("model weights are outside Argus scope: ") + key;
    }
    if (content.dump().size() > max_artifact_bytes) return "content exceeds the artifact byte bound";
    switch (candidate.kind) {
        case proposal_kind::memory: {
            if (!content.contains("key") || !content.at("key").is_string()) return "memory content requires a string key";
            const std::string key = content.at("key").get<std::string>();
            if (key.empty() || key.size() > 128) return "memory key is bounded to 128 bytes";
            if (!content.contains("value")) return "memory content requires a value";
            if (content.at("value").dump().size() > 16 * 1024) return "memory value is bounded to 16 KiB";
            break;
        }
        case proposal_kind::skill:
        case proposal_kind::procedure: {
            if (!content.contains("steps") || !content.at("steps").is_array()) return "content requires a steps array";
            const auto & steps = content.at("steps");
            if (steps.empty() || steps.size() > 32) return "steps is bounded to 1..32 entries";
            for (const auto & entry : steps) {
                if (!entry.is_string()) return "steps entries must be strings";
                if (entry.get<std::string>().empty() || entry.get<std::string>().size() > 512) {
                    return "steps entries are bounded to 512 bytes";
                }
            }
            if (content.contains("description")) {
                if (!content.at("description").is_string()) return "description must be a string";
                if (content.at("description").get<std::string>().size() > 1024) return "description is bounded to 1024 bytes";
            }
            break;
        }
    }
    return {};
}

} // namespace

bool runtime::check_schema_locked(const proposal & candidate, std::string & error) const {
    error = check_schema(candidate, max_artifact_bytes_);
    return error.empty();
}

bool runtime::check_provenance_locked(const proposal & candidate, std::string & error) const {
    if (!candidate.evidence.is_object()) { error = "evidence must be an object"; return false; }
    const std::string source = candidate.evidence.value("source", std::string());
    if (source.empty() || source.size() > 1024) { error = "evidence.source is required and bounded to 1024 bytes"; return false; }
    if (candidate.evidence.contains("sha256")) {
        if (!candidate.evidence.at("sha256").is_string() ||
                candidate.evidence.at("sha256").get<std::string>() != candidate.content_sha256) {
            error = "evidence.sha256 does not match the content digest";
            return false;
        }
    }
    return true;
}

bool runtime::check_duplicate_locked(const proposal & candidate, std::string & error) const {
    for (const auto & entry : artifacts_) {
        const artifact & stored = entry.second;
        if (stored.content_sha256 == candidate.content_sha256) {
            error = "duplicate of admitted artifact " + stored.id;
            return false;
        }
        if (stored.kind == candidate.kind && stored.name == candidate.name) {
            error = "an admitted " + std::string(proposal_kind_name(candidate.kind)) + " named " +
                    candidate.name + " already exists (" + stored.id + ")";
            return false;
        }
    }
    for (const auto & entry : proposals_) {
        const proposal & stored = entry.second;
        if (stored.id == candidate.id || stored.state == proposal_state::rejected) continue;
        if (stored.content_sha256 == candidate.content_sha256) {
            error = "duplicate of active proposal " + stored.id;
            return false;
        }
    }
    return true;
}

bool runtime::check_bounds_locked(const proposal & candidate, std::string & error) const {
    if (candidate.content.dump().size() > max_artifact_bytes_) {
        error = "content exceeds the artifact byte bound";
        return false;
    }
    if (candidate.evidence.dump().size() > 16 * 1024) {
        error = "evidence is bounded to 16 KiB";
        return false;
    }
    return true;
}

bool runtime::run_verification_locked(const proposal & candidate, std::string & detail) const {
    switch (candidate.kind) {
        case proposal_kind::memory: {
            try {
                const auto round_trip = nlohmann::json::parse(candidate.content.dump());
                if (round_trip != candidate.content) { detail = "memory value does not round-trip"; return false; }
            } catch (...) {
                detail = "memory value is not serializable";
                return false;
            }
            detail = "memory value round-trips";
            return true;
        }
        case proposal_kind::skill: {
            if (!skill_probe_) { detail = "no skill probe installed"; return false; }
            return skill_probe_(candidate, detail);
        }
        case proposal_kind::procedure: {
            if (!procedure_dry_run_) { detail = "no procedure dry-run installed"; return false; }
            return procedure_dry_run_(candidate, detail);
        }
    }
    detail = "unknown proposal kind";
    return false;
}

std::string runtime::model_verdict_locked(const proposal & candidate, int64_t & tokens) {
    tokens = 0;
    if (!model_verdict_) return "disabled";
    if (!reason_) return "unavailable";
    const std::string prompt = "Review this Argus admission candidate. Kind: " +
            std::string(proposal_kind_name(candidate.kind)) + ". Name: " + candidate.name +
            ".\nContent: " + clip(candidate.content.dump(), 2048) +
            "\nAnswer with approve or reject and one short reason.";
    std::string output;
    std::string error;
    const auto reason = reason_;
    // The main-context request may inspect Argus state. Never retain the
    // mission mutex across inference; caller revalidates before publication.
    mutex_.unlock();
    bool ok = false;
    try { ok = reason(role::reviewer, prompt, output, tokens, error); }
    catch (...) { ok = false; }
    mutex_.lock();
    if (!ok) return "unavailable";
    const std::string verdict = lower_ascii(trim_ascii(output));
    if (verdict.rfind("reject", 0) == 0) return "reject";
    if (verdict.rfind("approve", 0) == 0) return "approve";
    return "abstain";
}

action_result runtime::propose(role actor, const std::string & mission_id, proposal_kind kind,
        const std::string & name, const nlohmann::json & content, const nlohmann::json & evidence) {
    std::lock_guard<std::mutex> lock(mutex_);
    action_result result;
    result.mission_id = mission_id;
    if (!open_) { result.refused = true; result.reason = "argus runtime is not open"; return result; }
    const auto cap = check_capability(actor, "mission.propose");
    if (!cap.allowed) {
        record_refusal(actor, "mission.propose", cap.reason);
        return refused_result(actor, "mission.propose", cap);
    }
    const auto it = missions_.find(mission_id);
    if (it == missions_.end()) { result.refused = true; result.reason = "unknown mission: " + mission_id; return result; }
    if (mission_state_terminal(it->second.state)) {
        result.refused = true;
        result.state = it->second.state;
        result.reason = std::string("mission is already finished (") + mission_state_name(it->second.state) + ")";
        return result;
    }
    if (!evidence.is_object() || evidence.value("source", std::string()).empty()) {
        result.refused = true;
        result.reason = "evidence.source is required to stage a proposal";
        return result;
    }
    const int64_t now = clock_ ? clock_() : now_unix_ms();
    const std::string proposal_id = "proposal-" + std::to_string(journal_seq_ + 1);
    const std::string content_sha = sha256_hex(content.dump());
    nlohmann::json payload = {
        {"mission_id", mission_id},
        {"proposal_id", proposal_id},
        {"kind", proposal_kind_name(kind)},
        {"author", role_name(actor)},
        {"name", name},
        {"content", content},
        {"evidence", evidence},
        {"content_sha256", content_sha},
        {"created_unix_ms", now},
    };
    std::string error;
    if (!append_and_apply("proposal_staged", mission_id, actor, payload, error)) {
        result.refused = true;
        result.reason = error;
        return result;
    }
    result.ok = true;
    result.proposal_id = proposal_id;
    result.state = it->second.state;
    return result;
}

action_result runtime::review(role actor, const std::string & proposal_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    action_result result;
    result.proposal_id = proposal_id;
    if (!open_) { result.refused = true; result.reason = "argus runtime is not open"; return result; }
    const auto cap = check_capability(actor, "proposal.review");
    if (!cap.allowed) {
        record_refusal(actor, "proposal.review", cap.reason);
        return refused_result(actor, "proposal.review", cap);
    }
    const auto it = proposals_.find(proposal_id);
    if (it == proposals_.end()) { result.refused = true; result.reason = "unknown proposal: " + proposal_id; return result; }
    if (it->second.state != proposal_state::staged) {
        result.refused = true;
        result.reason = std::string("proposal is not staged (") + proposal_state_name(it->second.state) + ")";
        return result;
    }
    const std::string mission_id = it->second.mission_id;
    const int64_t now = clock_ ? clock_() : now_unix_ms();
    std::string error;
    if (!append_and_apply("proposal_reviewing", mission_id, actor,
            {{"mission_id", mission_id}, {"proposal_id", proposal_id}}, error)) {
        result.refused = true;
        result.reason = error;
        return result;
    }

    // The reference is still valid: apply_record updates in place.
    const proposal & candidate = proposals_.at(proposal_id);
    review_record review;
    std::vector<std::string> checks;
    std::string check_error;
    bool deterministic_ok = true;
    auto run_check = [&](const char * label, bool passed, const std::string & detail) {
        if (!passed) deterministic_ok = false;
        checks.push_back(std::string(label) + ": " + (passed ? std::string("ok") : detail));
    };
    run_check("schema", check_schema_locked(candidate, check_error), check_error);
    check_error.clear();
    run_check("provenance", check_provenance_locked(candidate, check_error), check_error);
    check_error.clear();
    run_check("duplicate", check_duplicate_locked(candidate, check_error), check_error);
    check_error.clear();
    run_check("bounds", check_bounds_locked(candidate, check_error), check_error);

    bool verification_ok = false;
    std::string verification_detail = "skipped (deterministic checks failed)";
    if (deterministic_ok) verification_ok = run_verification_locked(candidate, verification_detail);
    checks.push_back("verification: " + (verification_ok ? std::string("ok (") + verification_detail + ")"
                                                        : verification_detail));

    int64_t verdict_tokens = 0;
    std::string verdict = "skipped";
    if (deterministic_ok && verification_ok) verdict = model_verdict_locked(candidate, verdict_tokens);
    if (!open_ || !missions_.count(mission_id) || mission_state_terminal(missions_.at(mission_id).state)) {
        result.refused = true;
        result.reason = "mission changed while its review ran; proposal not promoted";
        return result;
    }
    checks.push_back("model_verdict: " + verdict +
            (verdict_tokens > 0 ? " (tokens=" + std::to_string(verdict_tokens) + ")" : std::string()));

    const bool approved = deterministic_ok && verification_ok && verdict != "reject";
    review.deterministic_ok = deterministic_ok;
    review.verification_ok = verification_ok;
    review.approved = approved;
    review.model_verdict = verdict;
    review.checks = checks;
    if (!approved) {
        review.reason = !deterministic_ok ? "deterministic checks failed"
                : !verification_ok ? "verification failed: " + verification_detail
                : "model verdict rejected";
    }

    if (approved) {
        if (!append_and_apply("proposal_approved", mission_id, actor,
                {{"mission_id", mission_id}, {"proposal_id", proposal_id},
                 {"review", review_to_json(review)}, {"verification_detail", verification_detail},
                 {"decided_unix_ms", now}}, error)) {
            result.refused = true;
            result.reason = error;
            return result;
        }
        result.ok = true;
        result.mission_id = mission_id;
        result.state = missions_.at(mission_id).state;
        return result;
    }

    if (!append_and_apply("proposal_rejected", mission_id, actor,
            {{"mission_id", mission_id}, {"proposal_id", proposal_id},
             {"reason", review.reason}, {"stage", "review"},
             {"review", review_to_json(review)}, {"decided_unix_ms", now}}, error)) {
        result.refused = true;
        result.reason = error;
        return result;
    }
    result.ok = false;
    result.refused = false;
    result.reason = review.reason;
    result.mission_id = mission_id;
    result.state = missions_.at(mission_id).state;
    return result;
}

action_result runtime::admit(role actor, const std::string & proposal_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    action_result result;
    result.proposal_id = proposal_id;
    if (!open_) { result.refused = true; result.reason = "argus runtime is not open"; return result; }
    const auto cap = check_capability(actor, "proposal.admit");
    if (!cap.allowed) {
        record_refusal(actor, "proposal.admit", cap.reason);
        return refused_result(actor, "proposal.admit", cap);
    }
    const auto it = proposals_.find(proposal_id);
    if (it == proposals_.end()) { result.refused = true; result.reason = "unknown proposal: " + proposal_id; return result; }
    if (it->second.state != proposal_state::approved) {
        result.refused = true;
        result.reason = std::string("proposal is not reviewer-approved (") + proposal_state_name(it->second.state) + ")";
        return result;
    }
    const std::string mission_id = it->second.mission_id;
    // 1257 - a declared, unverified definition of done blocks promotion.
    if (completion_gate_) {
        std::string gate_reason;
        if (!completion_gate_(mission_id, gate_reason)) {
            result.refused = true;
            result.reason = "definition-of-done gate: " + gate_reason;
            return result;
        }
    }
    const int64_t now = clock_ ? clock_() : now_unix_ms();
    artifact admitted;
    admitted.id = "artifact-" + std::to_string(journal_seq_ + 1);
    admitted.proposal_id = proposal_id;
    admitted.mission_id = mission_id;
    admitted.kind = it->second.kind;
    admitted.name = it->second.name;
    admitted.content = it->second.content;
    admitted.evidence = it->second.evidence;
    admitted.content_sha256 = it->second.content_sha256;
    admitted.admitted_unix_ms = now;

    // Artifact first: a crash before the journal append leaves an orphan that
    // is never reachable; a committed admission always has its artifact.
    {
        std::ofstream out(std::filesystem::u8path(artifacts_path_), std::ios::app | std::ios::binary);
        if (!out) {
            result.refused = true;
            result.reason = "cannot open the argus artifact store";
            return result;
        }
        out << artifact_to_json(admitted, true).dump() << "\n";
        out.flush();
        if (!out) {
            result.refused = true;
            result.reason = "cannot write the argus artifact store";
            return result;
        }
    }
    std::string error;
    if (!append_and_apply("proposal_admitted", mission_id, actor,
            {{"mission_id", mission_id}, {"proposal_id", proposal_id},
             {"artifact_id", admitted.id}, {"kind", proposal_kind_name(admitted.kind)},
             {"name", admitted.name}, {"content_sha256", admitted.content_sha256},
             {"admitted_unix_ms", now}}, error)) {
        result.refused = true;
        result.reason = error;
        return result;
    }
    artifacts_[admitted.id] = admitted;
    finish_mission_if_decided_locked(mission_id);
    result.ok = true;
    result.artifact_id = admitted.id;
    result.mission_id = mission_id;
    result.state = missions_.at(mission_id).state;
    return result;
}

action_result runtime::reject(role actor, const std::string & proposal_id, const std::string & reason) {
    std::lock_guard<std::mutex> lock(mutex_);
    action_result result;
    result.proposal_id = proposal_id;
    if (!open_) { result.refused = true; result.reason = "argus runtime is not open"; return result; }
    const auto cap = check_capability(actor, "proposal.reject");
    if (!cap.allowed) {
        record_refusal(actor, "proposal.reject", cap.reason);
        return refused_result(actor, "proposal.reject", cap);
    }
    const auto it = proposals_.find(proposal_id);
    if (it == proposals_.end()) { result.refused = true; result.reason = "unknown proposal: " + proposal_id; return result; }
    if (it->second.state == proposal_state::admitted || it->second.state == proposal_state::rejected) {
        result.refused = true;
        result.reason = std::string("proposal is already decided (") + proposal_state_name(it->second.state) + ")";
        return result;
    }
    const std::string bounded_reason = clip(trim_ascii(reason), 512);
    if (bounded_reason.empty()) { result.refused = true; result.reason = "rejection reason is required"; return result; }
    const std::string mission_id = it->second.mission_id;
    const int64_t now = clock_ ? clock_() : now_unix_ms();
    std::string error;
    if (!append_and_apply("proposal_rejected", mission_id, actor,
            {{"mission_id", mission_id}, {"proposal_id", proposal_id}, {"reason", bounded_reason},
             {"stage", "manager"}, {"decided_unix_ms", now}}, error)) {
        result.refused = true;
        result.reason = error;
        return result;
    }
    finish_mission_if_decided_locked(mission_id);
    result.ok = true;
    result.mission_id = mission_id;
    result.state = missions_.at(mission_id).state;
    return result;
}

void runtime::finish_mission_if_decided_locked(const std::string & mission_id) {
    const auto it = missions_.find(mission_id);
    if (it == missions_.end() || mission_state_terminal(it->second.state)) return;
    if (it->second.round_table.is_object() && it->second.round_table.value("schema", 0) == 1) return;
    if (it->second.proposal_ids.empty()) return;
    bool any_admitted = false;
    for (const auto & id : it->second.proposal_ids) {
        const auto p = proposals_.find(id);
        if (p == proposals_.end()) return;
        if (p->second.state == proposal_state::admitted) any_admitted = true;
        else if (p->second.state != proposal_state::rejected) return;
    }
    // 1257 - a completed mission needs its DoD verified by the reviewer;
    // otherwise the mission stays open instead of reporting completion.
    if (any_admitted && completion_gate_) {
        std::string gate_reason;
        if (!completion_gate_(mission_id, gate_reason)) return;
    }
    const int64_t now = clock_ ? clock_() : now_unix_ms();
    std::string error;
    append_and_apply(any_admitted ? "mission_completed" : "mission_rejected", mission_id, role::manager,
            {{"mission_id", mission_id}, {"finished_unix_ms", now}}, error);
    finish_submission_locked(mission_id);
}

bool runtime::ancestor_chain_locked(const std::string & mission_id,
        std::vector<std::string> & ancestors) const {
    ancestors.clear();
    const auto start = missions_.find(mission_id);
    if (start == missions_.end()) return false;
    std::set<std::string> seen;
    std::string current = start->second.parent_id;
    for (int hop = 0; hop <= max_supported_mission_depth + 1; ++hop) {
        if (current.empty()) return true;
        if (!seen.insert(current).second) return false;
        const auto it = missions_.find(current);
        if (it == missions_.end()) return false;
        ancestors.push_back(current);
        current = it->second.parent_id;
    }
    return false;
}

runtime::tree_usage runtime::tree_usage_locked(const std::string & root_id) const {
    tree_usage usage;
    for (const auto & entry : missions_) {
        const mission & m = entry.second;
        const bool in_tree = m.id == root_id || (!m.root_id.empty() && m.root_id == root_id);
        if (!in_tree) continue;
        ++usage.missions;
        usage.steps  += static_cast<int64_t>(m.steps.size());
        usage.tokens += m.tokens_used;
    }
    return usage;
}

std::string runtime::tree_bound_locked(const mission & target, bool at_limit_is_hit) const {
    const std::string root_id = target.root_id.empty() ? target.id : target.root_id;
    const auto root = missions_.find(root_id);
    if (root == missions_.end()) return "submission root is missing";
    const tree_budgets & tree = target.tree;
    const tree_usage usage = tree_usage_locked(root_id);
    const auto hit = [&](int64_t used, int64_t limit) {
        return at_limit_is_hit ? used >= limit : used > limit;
    };
    if (tree.max_total_steps > 0 && hit(usage.steps, tree.max_total_steps)) {
        return "tree max_total_steps reached (" + std::to_string(usage.steps) + "/" +
                std::to_string(tree.max_total_steps) + ")";
    }
    if (tree.max_total_tokens > 0 && hit(usage.tokens, tree.max_total_tokens)) {
        return "tree max_total_tokens reached (" + std::to_string(usage.tokens) + "/" +
                std::to_string(tree.max_total_tokens) + ")";
    }
    if (tree.max_total_wall_ms > 0 && root->second.started_unix_ms > 0) {
        const int64_t now = clock_ ? clock_() : now_unix_ms();
        if (now - root->second.started_unix_ms > tree.max_total_wall_ms) {
            return "tree max_total_wall_ms exceeded";
        }
    }
    return {};
}

void runtime::finish_submission_locked(const std::string & mission_id) {
    const auto it = missions_.find(mission_id);
    if (it == missions_.end()) return;
    if (it->second.parent_id.empty() || !mission_state_terminal(it->second.state) ||
            it->second.returned) {
        return;
    }
    // Copy what the record needs: applying it mutates the stored mission.
    const std::string parent_id = it->second.parent_id;
    const std::string root_id   = it->second.root_id;
    const mission_state state   = it->second.state;
    const size_t steps          = it->second.steps.size();
    const int64_t tokens        = it->second.tokens_used;
    const std::string reason    = it->second.stop_reason;
    const int64_t now           = clock_ ? clock_() : now_unix_ms();
    std::string error;
    append_and_apply("mission_returned", mission_id, role::manager,
            {{"mission_id", mission_id}, {"parent_id", parent_id}, {"root_id", root_id},
             {"state", mission_state_name(state)}, {"steps", steps}, {"tokens_used", tokens},
             {"reason", clip(reason, 512)}, {"returned_unix_ms", now}}, error);
}

void runtime::reconcile_submissions_locked() {
    // A mission can only become terminal once, so a bounded number of passes
    // always reaches a fixpoint; nothing here recurses.
    for (int pass = 0; pass < 4; ++pass) {
        bool changed = false;
        std::vector<std::string> ids;
        ids.reserve(missions_.size());
        for (const auto & entry : missions_) ids.push_back(entry.first);
        for (const auto & id : ids) {
            const auto it = missions_.find(id);
            if (it == missions_.end() || it->second.parent_id.empty()) continue;
            const mission target = it->second;
            std::vector<std::string> ancestors;
            if (!ancestor_chain_locked(id, ancestors)) {
                if (!mission_state_terminal(target.state)) {
                    std::string error;
                    append_and_apply("mission_bounded", id, role::manager,
                            {{"mission_id", id}, {"bound", "submission chain"},
                             {"reason", "submission chain is broken or cyclic"},
                             {"state", "bounded"},
                             {"finished_unix_ms", clock_ ? clock_() : now_unix_ms()}}, error);
                    changed = true;
                }
                finish_submission_locked(id);
                continue;
            }
            bool parent_finished = false;
            for (const auto & ancestor : ancestors) {
                const auto p = missions_.find(ancestor);
                if (p != missions_.end() && mission_state_terminal(p->second.state)) {
                    parent_finished = true;
                    break;
                }
            }
            if (parent_finished && !mission_state_terminal(target.state)) {
                std::string error;
                append_and_apply("mission_bounded", id, role::manager,
                        {{"mission_id", id}, {"bound", "parent mission"},
                         {"reason", "parent mission is no longer running"},
                         {"state", "bounded"},
                         {"finished_unix_ms", clock_ ? clock_() : now_unix_ms()}}, error);
                changed = true;
            }
            finish_submission_locked(id);
        }
        if (!changed) break;
    }
}

size_t runtime::recheck_decided_missions() {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<std::string> open;
    size_t terminal_before = 0;
    for (const auto & entry : missions_) {
        if (mission_state_terminal(entry.second.state)) ++terminal_before;
        else open.push_back(entry.first);
    }
    for (const auto & id : open) finish_mission_if_decided_locked(id);
    size_t terminal_after = 0;
    for (const auto & entry : missions_) {
        if (mission_state_terminal(entry.second.state)) ++terminal_after;
    }
    return terminal_after - terminal_before;
}

// ---------------------------------------------------------------------------
// Government registry
// ---------------------------------------------------------------------------

action_result runtime::government_create(role actor, const government & value) {
    std::lock_guard<std::mutex> lock(mutex_);
    action_result result;
    result.government_id = value.id;
    if (!open_) { result.refused = true; result.reason = "argus runtime is not open"; return result; }
    const auto cap = check_capability(actor, "government.create");
    if (!cap.allowed) {
        record_refusal(actor, "government.create", cap.reason);
        return refused_result(actor, "government.create", cap);
    }
    government validated = value;
    std::string error;
    if (!validate_government(validated, error)) {
        result.refused = true;
        result.reason = error;
        return result;
    }
    if (governments_.count(validated.id)) {
        result.refused = true;
        result.reason = "government already exists: " + validated.id;
        return result;
    }
    const int64_t now = clock_ ? clock_() : now_unix_ms();
    validated.created_unix_ms = now;
    validated.updated_unix_ms = now;
    if (!append_and_apply("government_created", "", actor, {{"government", government_to_json(validated)}}, error)) {
        result.refused = true;
        result.reason = error;
        return result;
    }
    result.ok = true;
    return result;
}

action_result runtime::government_update(role actor, const government & value) {
    std::lock_guard<std::mutex> lock(mutex_);
    action_result result;
    result.government_id = value.id;
    if (!open_) { result.refused = true; result.reason = "argus runtime is not open"; return result; }
    const auto cap = check_capability(actor, "government.update");
    if (!cap.allowed) {
        record_refusal(actor, "government.update", cap.reason);
        return refused_result(actor, "government.update", cap);
    }
    const auto existing = governments_.find(value.id);
    if (existing == governments_.end()) {
        result.refused = true;
        result.reason = "unknown government: " + value.id;
        return result;
    }
    government validated = value;
    std::string error;
    if (!validate_government(validated, error)) {
        result.refused = true;
        result.reason = error;
        return result;
    }
    const int64_t now = clock_ ? clock_() : now_unix_ms();
    validated.created_unix_ms = existing->second.created_unix_ms;
    validated.updated_unix_ms = now;
    if (!append_and_apply("government_updated", "", actor, {{"government", government_to_json(validated)}}, error)) {
        result.refused = true;
        result.reason = error;
        return result;
    }
    result.ok = true;
    return result;
}

action_result runtime::government_delete(role actor, const std::string & id) {
    std::lock_guard<std::mutex> lock(mutex_);
    action_result result;
    result.government_id = id;
    if (!open_) { result.refused = true; result.reason = "argus runtime is not open"; return result; }
    const auto cap = check_capability(actor, "government.delete");
    if (!cap.allowed) {
        record_refusal(actor, "government.delete", cap.reason);
        return refused_result(actor, "government.delete", cap);
    }
    if (!governments_.count(id)) {
        result.refused = true;
        result.reason = "unknown government: " + id;
        return result;
    }
    for (const auto & entry : runs_) {
        if (run_state_terminal(entry.second.state)) continue;
        if (std::find(entry.second.government_ids.begin(), entry.second.government_ids.end(), id) !=
                entry.second.government_ids.end()) {
            result.refused = true;
            result.reason = "government is used by active run " + entry.first;
            return result;
        }
    }
    std::string error;
    if (!append_and_apply("government_deleted", "", actor, {{"government_id", id}}, error)) {
        result.refused = true;
        result.reason = error;
        return result;
    }
    result.ok = true;
    return result;
}

action_result runtime::government_clone(role actor, const std::string & source_id,
        const std::string & new_id, const std::string & new_name) {
    government source;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        action_result result;
        result.government_id = new_id;
        if (!open_) { result.refused = true; result.reason = "argus runtime is not open"; return result; }
        const auto cap = check_capability(actor, "government.clone");
        if (!cap.allowed) {
            record_refusal(actor, "government.clone", cap.reason);
            return refused_result(actor, "government.clone", cap);
        }
        const auto it = governments_.find(source_id);
        if (it == governments_.end()) {
            result.refused = true;
            result.reason = "unknown government: " + source_id;
            return result;
        }
        source = it->second;
    }
    source.id = new_id.empty() ? source_id + "-copy-" + std::to_string(journal_records() + 1) : new_id;
    source.name = new_name.empty() ? source.name + " copy" : new_name;
    source.created_unix_ms = 0;
    source.updated_unix_ms = 0;
    return government_create(actor, source);
}

bool runtime::get_government(const std::string & id, government & out) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = governments_.find(id);
    if (it == governments_.end()) return false;
    out = it->second;
    return true;
}

std::vector<government> runtime::governments() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<government> out;
    out.reserve(governments_.size());
    for (const auto & entry : governments_) out.push_back(entry.second);
    return out;
}

nlohmann::json runtime::government_json(const std::string & id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = governments_.find(id);
    if (it == governments_.end()) return nlohmann::json{{"ok", false}, {"error", "unknown government: " + id}};
    nlohmann::json out = government_to_json(it->second);
    out["ok"] = true;
    out["plan"] = nlohmann::json::array();
    for (const auto & entry : government_plan(it->second)) {
        out["plan"].push_back({{"role", role_name(entry.actor)}, {"model", entry.model}});
    }
    return out;
}

nlohmann::json runtime::governments_json() const {
    std::lock_guard<std::mutex> lock(mutex_);
    nlohmann::json out = nlohmann::json::array();
    for (const auto & entry : governments_) out.push_back(government_to_json(entry.second));
    return out;
}

// ---------------------------------------------------------------------------
// Multi-government sweep
// ---------------------------------------------------------------------------

namespace {

std::string sweep_role_prompt(const government & gov, role actor, const std::string & task) {
    std::string agenda;
    if (gov.agendas.is_object() && gov.agendas.contains(role_name(actor)) &&
            gov.agendas.at(role_name(actor)).is_string()) {
        agenda = gov.agendas.at(role_name(actor)).get<std::string>();
    }
    std::string out = "Government: " + gov.name + " (" + gov.id + ").\nRole: " +
            role_name(actor) + ".\n";
    if (!agenda.empty()) out += "Agenda: " + agenda + "\n";
    out += "Task: " + task;
    return out;
}

} // namespace

std::string build_member_prompt(const member_prompt_parts & parts) {
    const auto section = [](const char * title, const std::string & body) {
        return body.empty() ? std::string()
                            : std::string(title) + ":\n" + body + "\n";
    };
    std::string out;
    out += "Role: " + parts.role + "\n";
    out += section("Identity",
                   "model=" + parts.model + "; preset=" + parts.preset + "; actor=" + parts.actor);
    out += section("Objective", parts.objective);
    std::string constraints = parts.constraints;
    const std::string bounds = budgets_to_json(parts.bounds).dump();
    constraints += (constraints.empty() ? std::string() : std::string("\n")) + "budgets (0 = unlimited, opt-in only): " + bounds;
    out += section("Constraints", constraints);
    out += section("Seeded source", parts.source);
    out += section("Memory archive excerpts", parts.archive_excerpts);
    out += section("Prior member outputs", parts.prior_outputs);
    out += section("Tool access", parts.tool_access);
    out += section("Output contract", parts.output_contract);
    return out;
}

namespace {

} // namespace

action_result runtime::run_start(role actor, const std::string & prompt,
        const std::vector<std::string> & government_ids, const sweep_options & options,
        const sweep_image & image) {
    action_result result;
    const std::string task = trim_ascii(prompt);
    std::vector<government> selected;
    sweep_options effective = options;
    budgets bounds;
    std::string run_id;
    sweep_backend * backend = nullptr;

    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!open_) { result.refused = true; result.reason = "argus runtime is not open"; return result; }
        const auto cap = check_capability(actor, "run.start");
        if (!cap.allowed) {
            record_refusal(actor, "run.start", cap.reason);
            return refused_result(actor, "run.start", cap);
        }
        if (task.empty()) {
            result.refused = true;
            result.reason = "prompt is required";
            return result;
        }
        if (!image.empty()) {
            if (image.bytes == 0 || image.bytes > max_sweep_image_bytes) {
                result.refused = true;
                result.reason = "image is bounded to 1.." + std::to_string(max_sweep_image_bytes) + " bytes";
                return result;
            }
            if (image.sha256.size() != 64) {
                result.refused = true;
                result.reason = "image sha256 is required (64 hex characters)";
                return result;
            }
            if (image.media_type.size() > 64 || image.path.size() > 4096) {
                result.refused = true;
                result.reason = "image media_type or path is over its bound";
                return result;
            }
        }
        if (sweep_backend_ == nullptr) {
            result.refused = true;
            result.reason = "no sweep backend is installed";
            return result;
        }
        // One sweep at a time: the hardware rule is one GPU model resident, and
        // two concurrent sweeps would each believe they own the main unload.
        for (const auto & entry : runs_) {
            if (run_state_terminal(entry.second.state)) continue;
            result.refused = true;
            result.reason = "another sweep is active: " + entry.first;
            return result;
        }
        backend = sweep_backend_;
        effective.max_governments = std::clamp(effective.max_governments, 1, max_governments_per_run_);
        if (government_ids.empty()) {
            result.refused = true;
            result.reason = "at least one government id is required";
            return result;
        }
        if (government_ids.size() > static_cast<size_t>(effective.max_governments)) {
            result.refused = true;
            result.reason = "at most " + std::to_string(effective.max_governments) + " governments per run";
            return result;
        }
        std::set<std::string> unique;
        for (const auto & id : government_ids) {
            if (!unique.insert(id).second) {
                result.refused = true;
                result.reason = "duplicate government id: " + id;
                return result;
            }
            const auto it = governments_.find(id);
            if (it == governments_.end()) {
                result.refused = true;
                result.reason = "unknown government: " + id;
                return result;
            }
            std::string validation_error;
            if (!validate_government(it->second, validation_error)) {
                result.refused = true;
                result.reason = "government " + id + " is invalid: " + validation_error;
                return result;
            }
            selected.push_back(it->second);
        }
        // Distinct-model accounting: sharing is fine; only a model that is
        // actually unavailable refuses the run.
        const std::vector<std::string> models = distinct_models(selected);
        std::vector<std::string> unavailable;
        for (const auto & model : models) {
            std::string why;
            if (!sweep_backend_->available(model, why)) {
                unavailable.push_back(why.empty() ? model : model + " (" + why + ")");
            }
        }
        if (!unavailable.empty()) {
            result.refused = true;
            result.reason = "unavailable model reference(s): ";
            for (size_t i = 0; i < unavailable.size(); ++i) {
                if (i) result.reason += ", ";
                result.reason += unavailable[i];
            }
            return result;
        }
        bounds = sweep_budgets_;
        run_id = "run-" + std::to_string(run_serial_ + 1);
        const int64_t now = clock_ ? clock_() : now_unix_ms();
        nlohmann::json ids = nlohmann::json::array();
        for (const auto & id : government_ids) ids.push_back(id);
        nlohmann::json model_list = nlohmann::json::array();
        for (const auto & model : models) model_list.push_back(model);
        std::string error;
        nlohmann::json image_json = {
            {"media_type", image.media_type},
            {"bytes", image.bytes},
            {"sha256", image.sha256},
        };
        if (!append_and_apply("run_started", run_id, actor,
                {{"run_id", run_id}, {"prompt", task}, {"government_ids", ids},
                 {"options", {{"continue_on_error", effective.continue_on_error},
                              {"max_governments", effective.max_governments}}},
                 {"models", model_list}, {"image", image_json},
                 {"created_unix_ms", now}, {"started_unix_ms", now}}, error)) {
            result.refused = true;
            result.reason = error;
            return result;
        }
    }

    sweep_run run;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        run = runs_.at(run_id);
        run.image = image; // the path stays process-local; the journal keeps the identity
    }

    auto append_run = [&](const std::string & type, const nlohmann::json & payload) {
        std::string error;
        return append_unlocked(type, run_id, role::manager, payload, error);
    };
    auto abort_now = [&]() { return abort_requested_unlocked(run_id); };
    auto stamp = [&]() { return clock_ ? clock_() : now_unix_ms(); };

    bool aborted = false;
    bool failed  = false;
    bool hard_stop = false;
    std::string stop_reason;

    // 1. The main model leaves the GPU exactly once.
    {
        std::string main_error;
        if (!backend->unload_main(main_error)) {
            run.main_error = "main model unload failed: " + main_error;
            run.state = run_state::failed;
            run.stop_reason = run.main_error;
            run.finished_unix_ms = stamp();
            append_run("run_finished", {{"run_id", run_id}, {"state", run_state_name(run.state)},
                    {"stop_reason", run.stop_reason}, {"main_unloaded", false}, {"main_restored", false},
                    {"main_error", run.main_error}, {"finished_unix_ms", run.finished_unix_ms}});
            {
                std::lock_guard<std::mutex> lock(mutex_);
                auto & stored = runs_[run_id];
                stored.state = run.state;
                stored.stop_reason = run.stop_reason;
                stored.main_unloaded = run.main_unloaded;
                stored.main_restored = run.main_restored;
                stored.main_error = run.main_error;
                stored.finished_unix_ms = run.finished_unix_ms;
            }
            result.run_id = run_id;
            result.run_state = run_state_name(run.state);
            result.reason = run.stop_reason;
            return result;
        }
        run.main_unloaded = true;
    }

    try {
        for (const auto & gov : selected) {
            if (abort_now()) { aborted = true; stop_reason = "aborted"; break; }

            auto mission_started = start_mission(role::manager, task, bounds, run_id);
            if (!mission_started.ok) {
                failed = true;
                stop_reason = "mission start failed: " + mission_started.reason;
                break;
            }
            const std::string mission_id = mission_started.mission_id;
            sweep_government_record gov_record;
            gov_record.government_id   = gov.id;
            gov_record.government_name = gov.name;
            gov_record.mission_id      = mission_id;
            append_run("run_government_started", {{"run_id", run_id}, {"government_id", gov.id},
                    {"government_name", gov.name}, {"mission_id", mission_id},
                    {"index", run.governments.size()}});

            bool gov_failed = false;
            std::string gov_error;
            const auto plan = government_plan(gov);
            for (size_t ri = 0; ri < plan.size(); ++ri) {
                if (abort_now()) { aborted = true; gov_failed = true; gov_error = "aborted"; break; }

                // Budgets are checked before any load, exactly like mission steps.
                mission view;
                if (!get_mission(mission_id, view)) { gov_failed = true; gov_error = "mission disappeared"; break; }
                if (view.state != mission_state::running) {
                    gov_failed = true;
                    gov_error = std::string("mission is not running (") + mission_state_name(view.state) + ")";
                    break;
                }
                std::string bound_error;
                if (view.bounds.max_steps > 0 && static_cast<int>(view.steps.size()) >= view.bounds.max_steps) {
                    bound_error = "max_steps reached (" + std::to_string(view.bounds.max_steps) + ")";
                } else if (view.bounds.max_tokens > 0 && view.tokens_used >= view.bounds.max_tokens) {
                    bound_error = "max_tokens reached (" + std::to_string(view.bounds.max_tokens) + ")";
                } else if (view.bounds.max_wall_ms > 0 && stamp() - view.started_unix_ms > view.bounds.max_wall_ms) {
                    bound_error = "max_wall_ms exceeded";
                }
                if (!bound_error.empty()) {
                    std::string error;
                    append_unlocked("mission_bounded", mission_id, role::manager,
                            {{"mission_id", mission_id}, {"bound", bound_error}, {"reason", bound_error},
                             {"state", "bounded"}, {"finished_unix_ms", stamp()}}, error);
                    gov_failed = true;
                    gov_error = bound_error;
                    break;
                }

                const role role_actor = plan[ri].actor;
                const std::string & model = plan[ri].model;
                std::string prior;
                for (const auto & prior_step : view.steps) {
                    if (!prior_step.output.empty())
                        prior += "[" + std::string(role_name(prior_step.actor)) + "] " + prior_step.output + "\n";
                }
                member_prompt_parts parts;
                parts.role = std::string(role_name(role_actor)) + " of government " + gov.name + " (" + gov.id + ")";
                parts.objective = sweep_role_prompt(gov, role_actor, task);
                parts.source = task;
                parts.prior_outputs = prior;
                parts.tool_access = bounds.allowed_tools.empty()
                    ? "No mission tool allow-list is set; server policy applies."
                    : "Allowed tools: " + [&] { std::string s; for (const auto & t : bounds.allowed_tools) { if (!s.empty()) s += ", "; s += t; } return s; }() + ".";
                parts.output_contract = "Answer the task directly and completely. There are no default token, step or wall-clock limits.";
                parts.model = model;
                parts.preset = model;
                parts.actor = "user";
                parts.bounds = bounds;
                std::string role_prompt = build_member_prompt(parts);
                std::string role_error;

                auto effective_vision = [&](const std::string & candidate, bool declared) {
                    if (declared) return true;
                    std::string why;
                    return backend->vision_capable(candidate, why);
                };
                const bool role_vision = effective_vision(model, plan[ri].vision_capable);

                auto save_step = [&](role step_actor, const char * action, const std::string & input,
                        const std::string & output, const std::string & step_model, bool ok,
                        const std::string & step_error, int64_t tokens, bool vision_capable) -> bool {
                    mission current;
                    get_mission(mission_id, current);
                    step_record record;
                    record.index = static_cast<int>(current.steps.size());
                    record.actor = step_actor;
                    record.action = action;
                    record.tool = gov.id;
                    record.input = input; // full text archived; display clipping only
                    record.output = output;
                    record.model = step_model;
                    record.government_id = gov.id;
                    record.government_name = gov.name;
                    record.ok = ok;
                    record.error = step_error;
                    record.tokens = tokens;
                    record.vision_capable = vision_capable;
                    record.at_unix_ms = stamp();
                    std::string append_error;
                    return append_unlocked("mission_step", mission_id, step_actor,
                            {{"mission_id", mission_id}, {"step", step_to_json(record)},
                             {"tokens_used", current.tokens_used + tokens}}, append_error);
                };

                // Vision handoff: at most one extra model per role step, only
                // when the role's own model cannot see images. A handoff
                // target must itself be vision capable, so it can never loop.
                std::string handoff_model;
                std::string handoff_context;
                std::string handoff_note;
                if (!image.empty() && !role_vision) {
                    std::string target = gov.vision_model;
                    if (!target.empty() && !effective_vision(target, false)) target.clear();
                    if (target.empty()) {
                        for (const auto & candidate_gov : selected) {
                            for (const auto & candidate : government_plan(candidate_gov)) {
                                if (candidate.model == model) continue;
                                if (effective_vision(candidate.model, candidate.vision_capable)) {
                                    target = candidate.model;
                                    break;
                                }
                            }
                            if (!target.empty()) break;
                        }
                    }
                    const std::string vision_prompt = "Vision review for government " + gov.name +
                            " (" + gov.id + "), role " + role_name(role_actor) + ".\nQuestion: " + task +
                            "\nDescribe the image and extract everything relevant to the question. "
                            "Be concise and factual.";
                    if (target.empty()) {
                        handoff_note = "[An image was supplied but could not be analyzed: no vision-capable "
                                "model is available. Continue text-only.]";
                        save_step(role_actor, "vision_handoff", vision_prompt, std::string(), std::string(),
                                false, "no vision-capable model is available", 0, false);
                    } else if (!backend->load(target, role_error)) {
                        handoff_note = "[An image was supplied but could not be analyzed: the vision model " +
                                target + " could not be loaded. Continue text-only.]";
                        save_step(role_actor, "vision_handoff", vision_prompt, std::string(), target,
                                false, "load failed: " + role_error, 0, true);
                    } else {
                        std::string described;
                        std::string image_error;
                        const bool saw = backend->query_image(image, vision_prompt, role_actor, described,
                                image_error);
                        const int64_t vision_tokens = saw
                                ? static_cast<int64_t>((described.size() + 3) / 4) : 0;
                        save_step(role_actor, "vision_handoff", vision_prompt, described, target, saw,
                                saw ? std::string() : image_error, vision_tokens, true);
                        std::string unload_error;
                        if (!backend->unload(target, unload_error)) {
                            gov_failed = true;
                            gov_error = "unload failed for vision model " + target + ": " + unload_error;
                            hard_stop = true;
                            break;
                        }
                        if (saw) {
                            handoff_model = target;
                            handoff_context = described;
                        } else {
                            handoff_note = "[An image was supplied but could not be analyzed: " +
                                    image_error + ". Continue text-only.]";
                        }
                    }
                }

                if (!backend->load(model, role_error)) {
                    append_run("run_role_completed", {{"run_id", run_id}, {"government_id", gov.id},
                            {"role", role_name(role_actor)}, {"model", model}, {"ok", false},
                            {"error", "load failed: " + role_error}, {"tokens", 0}, {"index", ri},
                            {"vision_capable", role_vision}, {"handoff", false}});
                    gov_failed = true;
                    gov_error = "load failed for " + model + ": " + role_error;
                    if (!effective.continue_on_error) break;
                    continue;
                }

                if (!handoff_context.empty()) {
                    role_prompt += "\n[Image analysis from " + handoff_model + "]\n" + handoff_context;
                } else if (!handoff_note.empty()) {
                    role_prompt += "\n" + handoff_note;
                }

                std::string answer;
                bool queried = false;
                if (!image.empty() && role_vision) {
                    queried = backend->query_image(image, role_prompt, role_actor, answer, role_error);
                } else {
                    queried = backend->query(role_prompt, role_actor, answer, role_error);
                }
                const int64_t tokens = queried ? static_cast<int64_t>((answer.size() + 3) / 4) : 0;

                // Save the answer durably before the model is unloaded, so a
                // partial sweep keeps every completed role.
                if (!save_step(role_actor, "sweep_query", role_prompt, answer, model, queried,
                        queried ? std::string() : role_error, tokens, role_vision)) {
                    gov_failed = true;
                    gov_error = "answer could not be saved";
                    hard_stop = true;
                }
                append_run("run_role_completed", {{"run_id", run_id}, {"government_id", gov.id},
                        {"role", role_name(role_actor)}, {"model", model}, {"ok", queried},
                        {"error", queried ? std::string() : role_error}, {"tokens", tokens},
                        {"index", ri}, {"vision_capable", role_vision},
                        {"handoff", !handoff_model.empty()}});

                std::string unload_error;
                const bool unloaded = backend->unload(model, unload_error);
                if (!unloaded) {
                    gov_failed = true;
                    gov_error = "unload failed for " + model + ": " + unload_error;
                    hard_stop = true;
                    break;
                }
                if (!queried) {
                    gov_failed = true;
                    gov_error = "query failed for " + model + ": " + role_error;
                    if (!effective.continue_on_error) break;
                }
            }

            // Close the mission honestly: completed only when every planned
            // role ran, aborted otherwise (including an operator abort). The
            // completion gate is consulted first: a blocked mission stays
            // running and is completed later when its DoD is verified.
            mission after;
            get_mission(mission_id, after);
            if (!mission_state_terminal(after.state)) {
                std::string error;
                if (!gov_failed) {
                    std::string gate_reason;
                    if (completion_gate_ && !completion_gate_(mission_id, gate_reason)) {
                        // A sweep mission has no proposals a later admission
                        // could re-decide, so it is closed as bounded instead
                        // of staying running forever - never reported as
                        // completed before its DoD is verified.
                        append_unlocked("mission_bounded", mission_id, role::manager,
                                {{"mission_id", mission_id}, {"bound", "definition-of-done gate"},
                                 {"reason", gate_reason}, {"state", "bounded"},
                                 {"finished_unix_ms", stamp()}}, error);
                        gov_record.error = "definition-of-done gate: " + gate_reason;
                    } else {
                        append_unlocked("mission_completed", mission_id, role::manager,
                                {{"mission_id", mission_id}, {"finished_unix_ms", stamp()}}, error);
                    }
                } else {
                    append_unlocked("mission_aborted", mission_id, role::manager,
                            {{"mission_id", mission_id}, {"reason", gov_error},
                             {"finished_unix_ms", stamp()}}, error);
                }
            }
            {
                std::lock_guard<std::mutex> lock(mutex_);
                finish_submission_locked(mission_id);
            }
            gov_record.ok = !gov_failed;
            gov_record.error = gov_error;
            append_run("run_government_finished", {{"run_id", run_id}, {"government_id", gov.id},
                    {"ok", gov_record.ok}, {"error", gov_record.error}});
            run.governments.push_back(std::move(gov_record));

            if (gov_failed) {
                failed = true;
                if (stop_reason.empty()) stop_reason = gov_error;
                if (!effective.continue_on_error) break;
            }
            if (hard_stop) break;
        }
    } catch (...) {
        // The hardware rule outranks every other result: restore the main
        // model even when the loop throws.
        if (run.main_unloaded && !run.main_restored) {
            try {
                std::string restore_error;
                if (backend->restore_main(restore_error)) {
                    run.main_restored = true;
                } else {
                    run.main_error = "main model restore failed: " + restore_error;
                }
            } catch (...) {
                run.main_error = "main model restore threw an exception";
            }
        }
        // A run that threw must still be terminal, or every later sweep is
        // refused as "another sweep is active". Close it and its open missions
        // before propagating; the original exception is never replaced.
        try {
            run.state = run_state::failed;
            if (run.stop_reason.empty()) run.stop_reason = "sweep threw an exception";
            int64_t finished_ms = 0;
            try { finished_ms = stamp(); } catch (...) { finished_ms = 0; }
            run.finished_unix_ms = finished_ms;
            std::vector<std::string> open_missions;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                for (const auto & entry : missions_) {
                    if (entry.second.run_id == run_id &&
                            !mission_state_terminal(entry.second.state)) {
                        open_missions.push_back(entry.first);
                    }
                }
            }
            for (const auto & mission_id : open_missions) {
                std::string error;
                append_unlocked("mission_aborted", mission_id, role::manager,
                        {{"mission_id", mission_id}, {"reason", "sweep failed"},
                         {"finished_unix_ms", finished_ms}}, error);
                std::lock_guard<std::mutex> lock(mutex_);
                finish_submission_locked(mission_id);
            }
            append_run("run_finished", {{"run_id", run_id}, {"state", run_state_name(run.state)},
                    {"stop_reason", run.stop_reason}, {"main_unloaded", run.main_unloaded},
                    {"main_restored", run.main_restored}, {"main_error", run.main_error},
                    {"finished_unix_ms", run.finished_unix_ms}});
            std::lock_guard<std::mutex> lock(mutex_);
            abort_requests_.erase(run_id);
            auto & stored = runs_[run_id];
            stored.state = run.state;
            stored.stop_reason = run.stop_reason;
            stored.main_unloaded = run.main_unloaded;
            stored.main_restored = run.main_restored;
            stored.main_error = run.main_error;
            stored.finished_unix_ms = run.finished_unix_ms;
        } catch (...) {
        }
        throw;
    }

    // 2. The main model is restored at the end, also after a failure.
    if (run.main_unloaded && !run.main_restored) {
        std::string restore_error;
        if (backend->restore_main(restore_error)) {
            run.main_restored = true;
        } else {
            run.main_error = "main model restore failed: " + restore_error;
            failed = true;
            if (stop_reason.empty()) stop_reason = run.main_error;
        }
    }
    if (aborted) {
        run.state = run_state::aborted;
        if (stop_reason.empty()) stop_reason = "aborted";
    } else if (failed) {
        run.state = run_state::failed;
    } else {
        run.state = run_state::completed;
    }
    run.stop_reason = stop_reason;
    run.finished_unix_ms = stamp();
    append_run("run_finished", {{"run_id", run_id}, {"state", run_state_name(run.state)},
            {"stop_reason", run.stop_reason}, {"main_unloaded", run.main_unloaded},
            {"main_restored", run.main_restored}, {"main_error", run.main_error},
            {"finished_unix_ms", run.finished_unix_ms}});
    {
        std::lock_guard<std::mutex> lock(mutex_);
        abort_requests_.erase(run_id);
        auto & stored = runs_[run_id];
        stored.state = run.state;
        stored.stop_reason = run.stop_reason;
        stored.main_unloaded = run.main_unloaded;
        stored.main_restored = run.main_restored;
        stored.main_error = run.main_error;
        stored.finished_unix_ms = run.finished_unix_ms;
    }
    result.run_id = run_id;
    result.run_state = run_state_name(run.state);
    result.ok = run.state == run_state::completed;
    result.reason = run.stop_reason;
    return result;
}

action_result runtime::run_abort(role actor, const std::string & run_id, const std::string & reason) {
    std::lock_guard<std::mutex> lock(mutex_);
    action_result result;
    result.run_id = run_id;
    if (!open_) { result.refused = true; result.reason = "argus runtime is not open"; return result; }
    const auto cap = check_capability(actor, "run.abort");
    if (!cap.allowed) {
        record_refusal(actor, "run.abort", cap.reason);
        return refused_result(actor, "run.abort", cap);
    }
    const auto it = runs_.find(run_id);
    if (it == runs_.end()) { result.refused = true; result.reason = "unknown run: " + run_id; return result; }
    if (run_state_terminal(it->second.state)) {
        result.refused = true;
        result.run_state = run_state_name(it->second.state);
        result.reason = std::string("run is already finished (") + run_state_name(it->second.state) + ")";
        return result;
    }
    const std::string bounded = clip(trim_ascii(reason), 512);
    abort_requests_.insert(run_id);
    it->second.stop_reason = bounded.empty() ? "abort requested" : "abort requested: " + bounded;
    result.ok = true;
    result.run_state = "aborting";
    result.reason = it->second.stop_reason;
    return result;
}

bool runtime::get_run(const std::string & id, sweep_run & out) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = runs_.find(id);
    if (it == runs_.end()) return false;
    out = it->second;
    return true;
}

std::vector<sweep_run> runtime::runs() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<sweep_run> out;
    out.reserve(runs_.size());
    for (const auto & entry : runs_) out.push_back(entry.second);
    return out;
}

nlohmann::json runtime::run_json(const std::string & id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = runs_.find(id);
    if (it == runs_.end()) return nlohmann::json{{"ok", false}, {"error", "unknown run: " + id}};
    nlohmann::json out = sweep_run_to_json(it->second);
    out["ok"] = true;
    out["abort_requested"] = abort_requests_.count(id) != 0;
    return out;
}

nlohmann::json runtime::runs_json() const {
    std::lock_guard<std::mutex> lock(mutex_);
    nlohmann::json out = nlohmann::json::array();
    for (const auto & entry : runs_) {
        nlohmann::json item = sweep_run_to_json(entry.second);
        item["abort_requested"] = abort_requests_.count(entry.first) != 0;
        out.push_back(std::move(item));
    }
    return out;
}

nlohmann::json runtime::visibility_json(size_t max_governments, size_t max_roles,
        size_t max_chars) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return visibility_locked(max_governments, max_roles, max_chars);
}

nlohmann::json runtime::visibility_locked(size_t max_governments, size_t max_roles,
        size_t max_chars) const {
    nlohmann::json sections = nlohmann::json::array();
    bool truncated = false;
    size_t shown = 0;
    size_t total_sections = 0;
    for (const auto & entry : missions_) {
        const mission & record = entry.second;
        if (record.run_id.empty()) continue;
        std::vector<const step_record *> executed;
        for (const auto & step : record.steps) {
            if (step.action != "sweep_query" && step.action != "vision_handoff") continue;
            // A role that never ran is never shown; a recorded handoff attempt
            // is shown even when it found no vision model.
            if (step.model.empty() && step.action != "vision_handoff") continue;
            executed.push_back(&step);
        }
        if (executed.empty()) continue;
        ++total_sections;
        if (shown >= max_governments) { truncated = true; continue; }
        const step_record & first = *executed.front();
        nlohmann::json section = {
            {"run_id", record.run_id},
            {"mission_id", record.id},
            {"government_id", first.government_id},
            {"government_name", first.government_name},
            {"state", mission_state_name(record.state)},
            {"prompt", clip(record.goal, max_chars)},
            {"roles", nlohmann::json::array()},
        };
        size_t roles_shown = 0;
        for (const step_record * step : executed) {
            if (roles_shown >= max_roles) { section["truncated"] = true; truncated = true; break; }
            section["roles"].push_back({
                {"role", role_name(step->actor)},
                {"model", step->model},
                {"prompt", clip(step->input, max_chars)},
                {"response", clip(step->output, max_chars)},
                {"ok", step->ok},
                {"error", step->error},
                {"vision_capable", step->vision_capable},
                {"handoff", step->action == "vision_handoff"},
                {"executed", true},
            });
            ++roles_shown;
        }
        sections.push_back(std::move(section));
        ++shown;
    }
    truncated = truncated || total_sections > shown;
    return {
        {"governments", sections},
        {"missions", missions_.size()},
        {"runs", runs_.size()},
        {"truncated", truncated},
    };
}

// ---------------------------------------------------------------------------
// Read-only views
// ---------------------------------------------------------------------------

bool runtime::get_mission(const std::string & id, mission & out) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = missions_.find(id);
    if (it == missions_.end()) return false;
    out = it->second;
    return true;
}

bool runtime::get_proposal(const std::string & id, proposal & out) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = proposals_.find(id);
    if (it == proposals_.end()) return false;
    out = it->second;
    return true;
}

bool runtime::find_artifact(proposal_kind kind, const std::string & name, artifact & out) const {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto & entry : artifacts_) {
        if (entry.second.kind == kind && entry.second.name == name) {
            out = entry.second;
            return true;
        }
    }
    return false;
}

bool runtime::get_artifact(const std::string & id, artifact & out) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = artifacts_.find(id);
    if (it == artifacts_.end()) return false;
    out = it->second;
    return true;
}

std::vector<mission> runtime::missions() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<mission> out;
    out.reserve(missions_.size());
    for (const auto & entry : missions_) out.push_back(entry.second);
    return out;
}

std::vector<proposal> runtime::proposals() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<proposal> out;
    out.reserve(proposals_.size());
    for (const auto & entry : proposals_) out.push_back(entry.second);
    return out;
}

std::vector<artifact> runtime::artifacts() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<artifact> out;
    out.reserve(artifacts_.size());
    for (const auto & entry : artifacts_) out.push_back(entry.second);
    return out;
}

nlohmann::json runtime::status_json() const {
    std::lock_guard<std::mutex> lock(mutex_);
    nlohmann::json missions = nlohmann::json::array();
    nlohmann::json running = nlohmann::json::array();
    for (const auto & entry : missions_) {
        missions.push_back(mission_to_json(entry.second));
        if (!mission_state_terminal(entry.second.state)) running.push_back(entry.second.id);
    }
    nlohmann::json proposals = nlohmann::json::array();
    int64_t staged = 0, approved = 0, admitted = 0, rejected = 0;
    for (const auto & entry : proposals_) {
        proposals.push_back(proposal_to_json(entry.second, false));
        switch (entry.second.state) {
            case proposal_state::staged:    ++staged; break;
            case proposal_state::reviewing: ++staged; break;
            case proposal_state::approved:  ++approved; break;
            case proposal_state::admitted:  ++admitted; break;
            case proposal_state::rejected:  ++rejected; break;
        }
    }
    nlohmann::json stored_artifacts = nlohmann::json::array();
    for (const auto & entry : artifacts_) stored_artifacts.push_back(artifact_to_json(entry.second, false));
    size_t active_runs = 0;
    for (const auto & entry : runs_) {
        if (!run_state_terminal(entry.second.state)) ++active_runs;
    }
    // Bounded government registry view for the dashboard roster panel.
    nlohmann::json government_list = nlohmann::json::array();
    for (const auto & entry : governments_) {
        if (government_list.size() >= 8) break;
        government_list.push_back(government_to_json(entry.second));
    }
    return {
        {"open", open_},
        {"dir", dir_},
        {"missions", missions},
        {"active_missions", running},
        {"proposals", proposals},
        {"artifacts", stored_artifacts},
        {"governments", government_list},
        {"counts", {
            {"missions", missions_.size()},
            {"active_missions", running.size()},
            {"proposals", proposals_.size()},
            {"staged", staged},
            {"approved", approved},
            {"admitted", admitted},
            {"rejected", rejected},
            {"artifacts", artifacts_.size()},
            {"governments", governments_.size()},
            {"runs", runs_.size()},
            {"active_runs", active_runs},
        }},
        {"roundtable", visibility_locked(6, 8, 2048)},
        {"journal_records", journal_seq_},
        {"receipts", receipts_.events().size()},
        {"last_error", last_error_},
    };
}

nlohmann::json runtime::mission_json(const std::string & id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = missions_.find(id);
    if (it == missions_.end()) return nlohmann::json{{"ok", false}, {"error", "unknown mission: " + id}};
    nlohmann::json out = mission_to_json(it->second);
    out["proposals"] = nlohmann::json::array();
    for (const auto & proposal_id : it->second.proposal_ids) {
        const auto p = proposals_.find(proposal_id);
        if (p != proposals_.end()) out["proposals"].push_back(proposal_to_json(p->second, true));
    }
    // The submission forest around this mission: direct children plus the
    // root's budget and its derived usage. Bounded by the tree budget.
    nlohmann::json children = nlohmann::json::array();
    for (const auto & entry : missions_) {
        if (entry.second.parent_id != id) continue;
        children.push_back({{"id", entry.first},
                {"state", mission_state_name(entry.second.state)},
                {"depth", entry.second.depth},
                {"returned", entry.second.returned},
                {"promoted", entry.second.promoted}});
    }
    out["children"] = children;
    const std::string root_id = it->second.root_id.empty() ? id : it->second.root_id;
    const auto root = missions_.find(root_id);
    if (root != missions_.end()) {
        const tree_usage usage = tree_usage_locked(root_id);
        out["tree"] = tree_budgets_to_json(root->second.tree);
        out["tree_usage"] = {{"missions", usage.missions}, {"steps", usage.steps},
                {"tokens", usage.tokens}};
    }
    size_t receipt_count = 0;
    for (const auto & event : receipts_.events()) {
        if (event.run_id == id) ++receipt_count;
    }
    out["receipts"] = receipt_count;
    return out;
}

nlohmann::json runtime::proposal_json(const std::string & id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = proposals_.find(id);
    if (it == proposals_.end()) return nlohmann::json{{"ok", false}, {"error", "unknown proposal: " + id}};
    nlohmann::json out = proposal_to_json(it->second, true);
    for (const auto & entry : artifacts_) {
        if (entry.second.proposal_id == id) out["artifact"] = artifact_to_json(entry.second, true);
    }
    return out;
}

uint64_t runtime::journal_records() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return journal_seq_;
}

size_t runtime::receipt_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return receipts_.events().size();
}

std::string runtime::receipts_path() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return receipts_path_;
}

std::string runtime::journal_path() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return journal_path_;
}

std::string runtime::artifacts_path() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return artifacts_path_;
}

std::string runtime::last_error() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return last_error_;
}

void runtime::set_reason_backend(reason_fn fn) {
    std::lock_guard<std::mutex> lock(mutex_);
    reason_ = std::move(fn);
}

void runtime::clear_reason_backend() {
    std::lock_guard<std::mutex> lock(mutex_);
    reason_ = nullptr;
}

void runtime::set_procedure_dry_run(verification_fn fn) {
    std::lock_guard<std::mutex> lock(mutex_);
    procedure_dry_run_ = std::move(fn);
}

void runtime::set_skill_probe(verification_fn fn) {
    std::lock_guard<std::mutex> lock(mutex_);
    skill_probe_ = std::move(fn);
}

void runtime::set_model_verdict(bool enabled) {
    std::lock_guard<std::mutex> lock(mutex_);
    model_verdict_ = enabled;
}

void runtime::set_completion_gate(completion_gate_fn fn) {
    std::lock_guard<std::mutex> lock(mutex_);
    completion_gate_ = std::move(fn);
}

void runtime::set_clock(clock_fn fn) {
    std::lock_guard<std::mutex> lock(mutex_);
    clock_ = std::move(fn);
}

void runtime::set_max_artifact_bytes(size_t bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (bytes >= 1024 && bytes <= (1 << 20)) max_artifact_bytes_ = bytes;
}

void runtime::set_sweep_backend(sweep_backend * backend) {
    std::lock_guard<std::mutex> lock(mutex_);
    sweep_backend_ = backend;
}

void runtime::set_sweep_budgets(const budgets & bounds) {
    std::lock_guard<std::mutex> lock(mutex_);
    sweep_budgets_ = bounds;
}

void runtime::set_sweep_limits(int max_governments_per_run) {
    std::lock_guard<std::mutex> lock(mutex_);
    max_governments_per_run_ = std::clamp(max_governments_per_run, 1, 8);
}

void runtime::set_tree_budgets(const tree_budgets & bounds) {
    std::lock_guard<std::mutex> lock(mutex_);
    tree_budgets parsed = bounds;
    std::string error;
    if (tree_budgets_from_json(tree_budgets_to_json(bounds), parsed, error)) tree_budgets_ = parsed;
}

tree_budgets runtime::get_tree_budgets() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return tree_budgets_;
}

} // namespace server_argus
