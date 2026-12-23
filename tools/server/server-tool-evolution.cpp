#include "server-tool-evolution.h"
#include "server-skill-storage.h"
#include <algorithm>
#include <chrono>
#include <set>
#include <limits>

namespace server_tool_evolution {
namespace {
using json = nlohmann::json;
namespace durable = server_skill_storage;
int64_t now_ms() { return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count(); }
bool fail(std::string * error, const std::string & reason) { if (error) *error = reason; return false; }
bool safe_name(const std::string & name) {
    return !name.empty() && name.size() <= 64 && name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_-") == std::string::npos;
}
bool valid_fixture(const replay_fixture & f) {
    return f.args.is_object() && f.provenance.is_object() && f.args.dump().size() <= 64 * 1024 &&
            f.expected_result.dump().size() <= 64 * 1024 && f.provenance.dump().size() <= 16 * 1024;
}
void identity(candidate & c) {
    c.source_sha256 = durable::sha256(c.source);
    json fixtures = json::array();
    for (const auto & f : c.fixtures) fixtures.push_back(evolution_loop::fixture_hash(f));
    c.fixtures_sha256 = durable::sha256(fixtures.dump());
    c.content_sha256 = durable::sha256(json{{"id", c.id}, {"name", c.name}, {"description", c.description},
            {"capability", c.capability}, {"version", c.version}, {"source_sha256", c.source_sha256},
            {"fixtures_sha256", c.fixtures_sha256}}.dump());
}
bool binding(const candidate & c, const json & receipt) {
    return receipt.is_object() && receipt.dump().size() <= 16 * 1024 &&
            receipt.value("candidate_sha256", std::string()) == c.content_sha256 &&
            receipt.value("fixtures_sha256", std::string()) == c.fixtures_sha256;
}
void clear_proofs(candidate & c) {
    c.replay_receipts.clear(); c.review_receipt = json::object(); c.promotion_receipt = json::object();
    c.reviewer.clear(); c.review_note.clear(); c.promoted_ms = 0; c.verification_epoch = 0;
}
}
namespace {
json stored_candidate(const candidate & c) { auto j = c.to_json(); j["source"] = c.source; return j; }
void read_store(const std::filesystem::path & path, std::map<std::string, candidate> & candidates, uint64_t & seq, std::string & hash) {
    if (!std::filesystem::exists(path)) return;
    const auto bytes = durable::read(path, 4 * 1024 * 1024); const auto doc = json::parse(bytes);
    durable::require(doc.is_object() && doc.size() == 2 && doc.at("sha256") == durable::sha256(doc.at("payload").dump()), "tool evolution store checksum mismatch");
    const auto & p = doc.at("payload");
    durable::require(p.is_object() && p.size() == 3 && p.at("schema") == 1 && p.at("seq").is_number_unsigned() &&
            p.at("candidates").is_array() && p.at("candidates").size() <= 256, "invalid evolution store payload");
    seq = p.at("seq").get<uint64_t>();
    for (const auto & j : p.at("candidates")) {
        candidate c;
        durable::require(j.at("version").is_number_unsigned(), "invalid candidate version type");
        c.id = j.at("id").get<std::string>(); c.name = j.at("name").get<std::string>();
        c.description = j.at("description").get<std::string>(); c.source = j.at("source").get<std::string>();
        c.capability = j.at("capability").get<std::string>(); c.version = j.at("version").get<uint64_t>();
        c.created_ms = j.at("created_ms").get<int64_t>(); c.promoted_ms = j.at("promoted_ms").get<int64_t>();
        c.reviewer = j.at("reviewer").get<std::string>(); c.review_note = j.at("review_note").get<std::string>();
        c.replay_detail = j.at("replay_detail").get<std::string>();
        const auto state = j.at("state").get<std::string>();
        bool valid_state = false;
        for (int i = 0; i <= 8; ++i) if (state == state_name(candidate_state(i))) { c.state = candidate_state(i); valid_state = true; }
        const auto number = c.id.rfind("tool-", 0) == 0 ? std::stoull(c.id.substr(5)) : 0;
        durable::require(number > 0 && number <= seq && c.id == "tool-" + std::to_string(number), "invalid durable candidate sequence");
        static const std::set<std::string> capabilities = {"read_only", "workspace_write", "process_exec", "memory_write", "network_local"};
        durable::require(capabilities.count(c.capability) != 0, "invalid stored capability");
        durable::require(valid_state && safe_name(c.name) && !c.id.empty() && c.id.size() <= 64 && c.version > 0 &&
                !c.source.empty() && c.source.size() <= 64 * 1024 && !c.description.empty() && c.description.size() <= 400 &&
                c.reviewer.size() <= 256 && c.review_note.size() <= 4096 && c.replay_detail.size() <= 1024 &&
                c.created_ms >= 0 && c.promoted_ms >= 0, "invalid evolution candidate bounds");
        durable::require(j.at("fixtures").is_array() && j.at("fixtures").size() <= 16, "invalid fixture count");
        for (const auto & f : j.at("fixtures")) {
            replay_fixture fixture{f.at("args"), f.at("expected_result"), f.at("provenance")};
            durable::require(valid_fixture(fixture), "invalid stored fixture"); c.fixtures.push_back(std::move(fixture));
        }
        c.replay_receipts = j.at("replay_receipts").get<std::vector<json>>();
        c.review_receipt = j.at("review_receipt"); c.promotion_receipt = j.at("promotion_receipt");
        durable::require(c.replay_receipts.size() <= 16 && c.review_receipt.is_object() && c.promotion_receipt.is_object() &&
                c.review_receipt.dump().size() <= 16 * 1024 && c.promotion_receipt.dump().size() <= 16 * 1024, "invalid stored receipts");
        for (const auto & r : c.replay_receipts) durable::require(r.is_object() && r.dump().size() <= 16 * 1024, "invalid stored replay receipt");
        identity(c);
        durable::require(c.source_sha256 == j.at("source_sha256") && c.content_sha256 == j.at("content_sha256") &&
                c.fixtures_sha256 == j.at("fixtures_sha256") && stored_candidate(c) == j, "stored candidate identity mismatch");
        durable::require(candidates.emplace(c.id, c).second, "duplicate stored candidate");
    }
    hash = durable::sha256(bytes);
}
bool verify_replay_chain(const candidate & c, const evolution_loop::fixture_verifier & check_fixture,
        const evolution_loop::replay_verifier & check_run, std::string & reason) {
    if (!check_fixture || !check_run || c.fixtures.empty() || c.replay_receipts.size() != c.fixtures.size())
        return fail(&reason, "current provenance/worker verifiers and complete replay receipts required");
    std::string artifact;
    for (size_t i = 0; i < c.fixtures.size(); ++i) {
        const auto & f = c.fixtures[i]; const auto & r = c.replay_receipts[i];
        if (!binding(c, r) || r.value("fixture_sha256", std::string()) != evolution_loop::fixture_hash(f) ||
                r.value("result_sha256", std::string()) != durable::sha256(f.expected_result.dump()) ||
                !durable::is_sha256(r.value("artifact_sha256", std::string())) || r.value("runner_identity", std::string()).empty())
            return fail(&reason, "stored replay receipt differs from its fixture");
        if (artifact.empty()) artifact = r.at("artifact_sha256").get<std::string>();
        if (artifact != r.at("artifact_sha256")) return fail(&reason, "stored replay artifact identity changed");
        if (!check_fixture(c, f, reason) || !check_run(c, f, execution_result{f.expected_result, r}, reason))
            return fail(&reason, reason.empty() ? "stored replay authentication failed" : reason);
    }
    return true;
}
bool verify_review_chain(const candidate & c, const evolution_loop::review_verifier & check, std::string & reason) {
    const auto & r = c.review_receipt;
    if (!check || !binding(c, r) || r.value("replay_receipts_sha256", std::string()) != evolution_loop::replay_receipts_hash(c) ||
            r.value("reviewer", std::string()) != c.reviewer || !r.value("approve", false) ||
            r.value("note_sha256", std::string()) != durable::sha256(c.review_note)) return fail(&reason, "stored approval binding differs");
    if (!check(c, true, c.reviewer, c.review_note, r, reason)) return fail(&reason, reason.empty() ? "stored reviewer authentication failed" : reason);
    return true;
}
// 1273 - one process-wide registry of promoted tools. Promotion is its only
// writer; the runtime hub's manifest, capability and dispatch paths read it.
std::mutex & promoted_mu() { static std::mutex mu; return mu; }
std::map<std::string, promoted_tool> & promoted_tools() {
    static std::map<std::string, promoted_tool> tools; return tools;
}
json value_schema(const json & value) {
    if (value.is_string()) return {{"type", "string"}};
    if (value.is_boolean()) return {{"type", "boolean"}};
    if (value.is_number_integer() || value.is_number_unsigned()) return {{"type", "integer"}};
    if (value.is_number_float()) return {{"type", "number"}};
    if (value.is_object()) return {{"type", "object"}};
    if (value.is_array()) return {{"type", "array"}};
    return json::object();
}
// The model-visible schema is derived from the exact replay-qualified fixture
// arguments: every observed key becomes an optional property, and a key is
// required only when every fixture supplied it. The worker still validates
// the whole argument object; additionalProperties keeps that object intact.
json parameters_from(const candidate & c) {
    json properties = json::object();
    std::vector<std::string> required;
    bool first = true;
    for (const auto & f : c.fixtures) {
        std::set<std::string> keys;
        for (auto it = f.args.begin(); it != f.args.end(); ++it) {
            keys.insert(it.key());
            if (!properties.contains(it.key())) properties[it.key()] = value_schema(it.value());
        }
        if (first) { required.assign(keys.begin(), keys.end()); first = false; }
        else {
            std::vector<std::string> both;
            std::set_intersection(required.begin(), required.end(), keys.begin(), keys.end(), std::back_inserter(both));
            required = std::move(both);
        }
    }
    json parameters = {{"type", "object"}, {"properties", properties}, {"additionalProperties", true}};
    if (!required.empty()) parameters["required"] = required;
    return parameters;
}
bool published_name_conflict(const std::string & name, const std::string & content_sha256) {
    std::lock_guard<std::mutex> lock(promoted_mu());
    const auto it = promoted_tools().find(name);
    return it != promoted_tools().end() && it->second.content_sha256 != content_sha256;
}
void publish_promoted(const candidate & c, const json & receipt) {
    promoted_tool value;
    value.candidate_id = c.id; value.name = c.name; value.description = c.description;
    value.capability = c.capability; value.parameters = parameters_from(c);
    value.content_sha256 = c.content_sha256; value.promotion_receipt = receipt;
    std::lock_guard<std::mutex> lock(promoted_mu());
    auto & tools = promoted_tools();
    const auto it = tools.find(value.name);
    if (it == tools.end()) tools.emplace(value.name, std::move(value));
    else if (it->second.content_sha256 == value.content_sha256) it->second = std::move(value);
}
}
bool evolution_loop::open(const std::string & path_string, std::string * error) {
    std::lock_guard<std::mutex> lock(mu_);
    try {
        durable::require(!path_string.empty(), "empty evolution store path");
        const auto path = std::filesystem::absolute(std::filesystem::u8path(path_string)).lexically_normal();
        durable::writer_lock writer(path.parent_path()); std::map<std::string, candidate> candidates; uint64_t seq = 0; std::string hash;
        read_store(path, candidates, seq, hash); candidates_ = std::move(candidates); seq_ = seq;
        store_path_ = path.u8string(); store_hash_ = hash; store_healthy_ = true; store_error_.clear(); ++verification_epoch_; return true;
    } catch (const std::exception & ex) { store_healthy_ = false; store_error_ = ex.what(); return fail(error, store_error_); }
}
bool evolution_loop::begin_locked(std::shared_ptr<void> & writer, std::string * error) const {
    if (!store_healthy_) return fail(error, store_error_);
    if (store_path_.empty()) return true;
    const auto path = std::filesystem::u8path(store_path_);
    try { writer = std::make_shared<durable::writer_lock>(path.parent_path()); }
    catch (const std::exception & ex) { return fail(error, ex.what()); }
    try {
        const auto current = std::filesystem::exists(path) ? durable::sha256(durable::read(path, 4 * 1024 * 1024)) : std::string();
        if (current != store_hash_) {
            durable::require(!current.empty(), "evolution store disappeared");
            std::map<std::string, candidate> candidates; uint64_t seq = 0; std::string hash;
            read_store(path, candidates, seq, hash); candidates_ = std::move(candidates); seq_ = seq; store_hash_ = hash;
        }
        return true;
    } catch (const std::exception & ex) { store_healthy_ = false; store_error_ = ex.what(); return fail(error, store_error_); }
}
bool evolution_loop::persist_locked(std::string * error) {
    if (store_path_.empty()) return true;
    try {
        json rows = json::array(); for (const auto & kv : candidates_) rows.push_back(stored_candidate(kv.second));
        const json payload{{"schema", 1}, {"seq", seq_}, {"candidates", rows}};
        const auto bytes = json{{"payload", payload}, {"sha256", durable::sha256(payload.dump())}}.dump() + "\n";
        durable::require(bytes.size() <= 4 * 1024 * 1024, "evolution store exceeds control-file bound");
        const auto path = std::filesystem::u8path(store_path_); durable::write_atomic(path, bytes);
        durable::require(durable::read(path, 4 * 1024 * 1024) == bytes, "evolution store readback mismatch");
        store_hash_ = durable::sha256(bytes); return true;
    } catch (const std::exception & ex) { store_healthy_ = false; store_error_ = ex.what(); return fail(error, store_error_); }
}
bool evolution_loop::commit_locked(const std::function<void()> & mutate, std::string * error) {
    const auto previous = candidates_; const auto seq = seq_;
    try { mutate(); if (persist_locked(error)) return true; }
    catch (const std::exception & ex) { fail(error, ex.what()); }
    candidates_ = previous; seq_ = seq; return false;
}
json evolution_loop::storage_status() const {
    std::lock_guard<std::mutex> lock(mu_); std::shared_ptr<void> writer; std::string error;
    const bool healthy = begin_locked(writer, &error);
    return {{"enabled", !store_path_.empty()}, {"healthy", healthy}, {"error", error}, {"candidates", candidates_.size()}};
}
const char * state_name(candidate_state s) {
    switch (s) {
        case candidate_state::discovered: return "discovered";
        case candidate_state::replay_failed: return "replay_failed";
        case candidate_state::replayed: return "replayed";
        case candidate_state::approved: return "approved";
        case candidate_state::rejected: return "rejected";
        case candidate_state::promoted: return "promoted";
        case candidate_state::replaying: return "replaying";
        case candidate_state::reviewing: return "reviewing";
        case candidate_state::promoting: return "promoting";
    }
    return "unknown";
}
std::string evolution_loop::fixture_hash(const replay_fixture & f) {
    return durable::sha256(json{{"args", f.args}, {"expected_result", f.expected_result}, {"provenance", f.provenance}}.dump());
}
std::string evolution_loop::replay_receipts_hash(const candidate & c) { return durable::sha256(json(c.replay_receipts).dump()); }
json candidate::to_json() const {
    json fixtures_json = json::array();
    for (const auto & f : fixtures) fixtures_json.push_back({{"args", f.args}, {"expected_result", f.expected_result}, {"provenance", f.provenance}});
    return {{"id", id}, {"name", name}, {"description", description}, {"source_bytes", source.size()}, {"capability", capability},
            {"fixtures", fixtures_json}, {"state", state_name(state)}, {"replay_detail", replay_detail}, {"reviewer", reviewer},
            {"review_note", review_note}, {"created_ms", created_ms}, {"promoted_ms", promoted_ms}, {"version", version},
            {"source_sha256", source_sha256}, {"content_sha256", content_sha256}, {"fixtures_sha256", fixtures_sha256},
            {"replay_receipts", replay_receipts}, {"review_receipt", review_receipt}, {"promotion_receipt", promotion_receipt}};
}
void evolution_loop::set_fixture_verifier(fixture_verifier fn) { std::lock_guard<std::mutex> lock(mu_); fixture_verifier_ = std::move(fn); ++verification_epoch_; }
void evolution_loop::set_replay_verifier(replay_verifier fn) { std::lock_guard<std::mutex> lock(mu_); replay_verifier_ = std::move(fn); ++verification_epoch_; }
void evolution_loop::set_review_verifier(review_verifier fn) { std::lock_guard<std::mutex> lock(mu_); review_verifier_ = std::move(fn); ++verification_epoch_; }
void evolution_loop::set_promotion_verifier(promotion_verifier fn) { std::lock_guard<std::mutex> lock(mu_); promotion_verifier_ = std::move(fn); ++verification_epoch_; }
void evolution_loop::set_recovery_verifier(recovery_verifier fn) { std::lock_guard<std::mutex> lock(mu_); recovery_verifier_ = std::move(fn); ++verification_epoch_; }
void evolution_loop::set_max_candidates(size_t n) { std::lock_guard<std::mutex> lock(mu_); max_candidates_ = std::clamp<size_t>(n, 1, 256); }
bool evolution_loop::discover(candidate value, std::string * id, std::string * error) {
    static const std::set<std::string> capabilities = {"read_only", "workspace_write", "process_exec", "memory_write", "network_local"};
    if (!safe_name(value.name)) return fail(error, "invalid safe tool name");
    if (value.description.empty() || value.description.size() > 400 || value.source.empty() || value.source.size() > 64 * 1024)
        return fail(error, "description/source missing or oversized");
    if (!capabilities.count(value.capability)) return fail(error, "unknown declared capability");
    if (value.fixtures.size() > 16) return fail(error, "too many fixtures");
    for (const auto & f : value.fixtures) if (!valid_fixture(f)) return fail(error, "invalid fixture");
    std::lock_guard<std::mutex> lock(mu_); std::shared_ptr<void> writer;
    if (!begin_locked(writer, error)) return false;
    if (seq_ == std::numeric_limits<uint64_t>::max()) return fail(error, "candidate sequence exhausted");
    if (candidates_.size() >= max_candidates_) return fail(error, "tool candidate queue is full");
    for (const auto & kv : candidates_) if (kv.second.name == value.name && kv.second.state != candidate_state::rejected)
        return fail(error, "a candidate for that name is queued");
    value.id = "tool-" + std::to_string(seq_ + 1); value.version = 1; value.state = candidate_state::discovered;
    value.created_ms = now_ms(); value.replay_detail.clear(); clear_proofs(value); identity(value);
    const auto assigned = value.id;
    if (!commit_locked([&] { ++seq_; candidates_.emplace(assigned, std::move(value)); }, error)) return false;
    if (id) *id = assigned; return true;
}
bool evolution_loop::add_fixture(const std::string & id, replay_fixture f, std::string * error) {
    if (!valid_fixture(f)) return fail(error, "fixture must have bounded object args/provenance and bounded expected result");
    std::lock_guard<std::mutex> lock(mu_); std::shared_ptr<void> writer;
    if (!begin_locked(writer, error)) return false; auto it = candidates_.find(id);
    if (it == candidates_.end()) return fail(error, "unknown tool candidate");
    auto & c = it->second;
    if (c.state == candidate_state::replaying || c.state == candidate_state::reviewing || c.state == candidate_state::promoting ||
            c.state == candidate_state::promoted || c.state == candidate_state::rejected) return fail(error, "candidate is immutable in its current state");
    if (c.version == std::numeric_limits<uint64_t>::max()) return fail(error, "candidate version exhausted");
    if (c.fixtures.size() >= 16) return fail(error, "too many fixtures");
    return commit_locked([&] { c.fixtures.push_back(std::move(f)); ++c.version; clear_proofs(c); identity(c); c.state = candidate_state::discovered; c.replay_detail.clear(); }, error);
}
bool evolution_loop::replay(const std::string &, const replay_executor &, std::string * error) {
    return fail(error, "legacy replay callback has no isolated execution receipt; use replay_isolated");
}
bool evolution_loop::promote(const std::string &, const promoter &, std::string * error) {
    return fail(error, "legacy promoter has no immutable artifact receipt; use promote_isolated");
}
bool evolution_loop::finish(const candidate & snapshot, candidate_state busy, candidate_state success, uint64_t epoch,
        const std::string & failure, const std::function<void(candidate &)> & commit, std::string * error) {
    std::lock_guard<std::mutex> lock(mu_); std::shared_ptr<void> writer;
    if (!begin_locked(writer, error)) return false; auto it = candidates_.find(snapshot.id);
    if (it == candidates_.end()) return fail(error, "candidate disappeared during transition");
    auto & c = it->second;
    if (c.state != busy || c.version != snapshot.version || c.content_sha256 != snapshot.content_sha256 || verification_epoch_ != epoch) {
        if (c.state == busy) commit_locked([&] { c.state = candidate_state::discovered; clear_proofs(c); }, error);
        return fail(error, "candidate or trusted verifier policy changed during transition");
    }
    if (!failure.empty()) {
        const auto detail = failure.substr(0, 1024);
        if (!commit_locked([&] { c.state = busy == candidate_state::replaying ? candidate_state::replay_failed :
                (busy == candidate_state::reviewing ? candidate_state::replayed : candidate_state::approved); c.replay_detail = detail; }, error)) return false;
        return fail(error, detail);
    }
    return commit_locked([&] { commit(c); c.state = success; c.verification_epoch = epoch; }, error);
}
bool evolution_loop::replay_isolated(const std::string & id, const isolated_executor & run, std::string * error) {
    candidate snapshot; fixture_verifier check_fixture; replay_verifier check_run; uint64_t epoch;
    {
        std::lock_guard<std::mutex> lock(mu_); std::shared_ptr<void> writer;
    if (!begin_locked(writer, error)) return false; auto it = candidates_.find(id);
        if (it == candidates_.end()) return fail(error, "unknown tool candidate");
        auto & c = it->second;
        if (c.state != candidate_state::discovered && c.state != candidate_state::replay_failed && c.state != candidate_state::replayed)
            return fail(error, "candidate cannot replay in its current state");
        if (c.fixtures.empty() || !fixture_verifier_ || !replay_verifier_ || !run)
            return fail(error, "replay needs fixtures, authenticated provenance and an isolated worker verifier");
        snapshot = c; check_fixture = fixture_verifier_; check_run = replay_verifier_; epoch = verification_epoch_;
        if (!commit_locked([&] { clear_proofs(c); c.state = candidate_state::replaying; }, error)) return false;
    }
    std::string reason; std::vector<json> receipts; std::string artifact;
    try {
        // Validate the entire corpus before any worker callback is invoked.
        for (const auto & f : snapshot.fixtures) if (!check_fixture(snapshot, f, reason)) {
            if (reason.empty()) reason = "fixture provenance authentication failed"; break;
        }
        if (reason.empty()) for (const auto & f : snapshot.fixtures) {
            execution_result result;
            if (!run(snapshot, f, result, reason)) { if (reason.empty()) reason = "isolated worker failed"; break; }
            const auto & receipt = result.receipt;
            if (result.result.dump().size() > 64 * 1024 || result.result != f.expected_result || !binding(snapshot, receipt) ||
                    receipt.value("fixture_sha256", std::string()) != fixture_hash(f) ||
                    receipt.value("result_sha256", std::string()) != durable::sha256(result.result.dump()) ||
                    !durable::is_sha256(receipt.value("artifact_sha256", std::string())) ||
                    receipt.value("runner_identity", std::string()).empty() || receipt.value("runner_identity", std::string()).size() > 256) {
                reason = "worker result or receipt differs from the bound replay inputs"; break;
            }
            if (artifact.empty()) artifact = receipt.at("artifact_sha256").get<std::string>();
            if (artifact != receipt.at("artifact_sha256")) { reason = "replay used different artifacts across fixtures"; break; }
            if (!check_run(snapshot, f, result, reason)) { if (reason.empty()) reason = "worker receipt authentication failed"; break; }
            receipts.push_back(receipt);
        }
    } catch (...) { reason = "replay verifier or isolated worker raised an exception"; }
    return finish(snapshot, candidate_state::replaying, candidate_state::replayed, epoch, reason,
            [&](candidate & c) { c.replay_receipts = receipts; c.replay_detail = "all " + std::to_string(receipts.size()) + " authenticated fixtures reproduced exactly"; }, error);
}
bool evolution_loop::review(const std::string & id, bool approve, const std::string & reviewer, const std::string & note, std::string * error) {
    return review(id, approve, reviewer, note, json::object(), error);
}
bool evolution_loop::review(const std::string & id, bool approve, const std::string & reviewer, const std::string & note,
        const json & receipt, std::string * error) {
    if (reviewer.empty() || reviewer.size() > 256 || note.empty() || note.size() > 4096) return fail(error, "bounded reviewer identity and note required");
    candidate snapshot; review_verifier check; fixture_verifier check_fixture; replay_verifier check_run; uint64_t epoch;
    {
        std::lock_guard<std::mutex> lock(mu_); std::shared_ptr<void> writer;
    if (!begin_locked(writer, error)) return false; auto it = candidates_.find(id);
        if (it == candidates_.end()) return fail(error, "unknown tool candidate");
        const auto & c = it->second;
        if (c.state != candidate_state::replayed || !fixture_verifier_ || !replay_verifier_ || !review_verifier_)
            return fail(error, "review requires current authenticated replay and trusted reviewer verifier");
        snapshot = c; check = review_verifier_; check_fixture = fixture_verifier_; check_run = replay_verifier_; epoch = verification_epoch_;
        if (!commit_locked([&] { it->second.state = candidate_state::reviewing; }, error)) return false;
    }
    std::string reason;
    try {
        if (!verify_replay_chain(snapshot, check_fixture, check_run, reason)) {
            if (reason.empty()) reason = "current replay provenance authentication failed";
        } else if (!binding(snapshot, receipt) || receipt.value("replay_receipts_sha256", std::string()) != replay_receipts_hash(snapshot) ||
                receipt.value("reviewer", std::string()) != reviewer || !receipt.contains("approve") || !receipt.at("approve").is_boolean() ||
                receipt.at("approve") != approve || receipt.value("note_sha256", std::string()) != durable::sha256(note)) reason = "review receipt is not bound to the exact candidate/replay/decision";
        else if (!check(snapshot, approve, reviewer, note, receipt, reason) && reason.empty()) reason = "reviewer authentication failed";
    } catch (...) { reason = "review verifier raised an exception"; }
    return finish(snapshot, candidate_state::reviewing, approve ? candidate_state::approved : candidate_state::rejected, epoch, reason,
            [&](candidate & c) { c.reviewer = reviewer; c.review_note = note; c.review_receipt = receipt; }, error);
}
bool evolution_loop::promote_isolated(const std::string & id, const artifact_registrar & install, std::string * error) {
    candidate snapshot; promotion_verifier check; fixture_verifier check_fixture; replay_verifier check_run; review_verifier check_review; uint64_t epoch;
    {
        std::lock_guard<std::mutex> lock(mu_); std::shared_ptr<void> writer;
    if (!begin_locked(writer, error)) return false; auto it = candidates_.find(id);
        if (it == candidates_.end()) return fail(error, "unknown tool candidate");
        const auto & c = it->second;
        if (c.state != candidate_state::approved || !fixture_verifier_ || !replay_verifier_ || !review_verifier_ || !promotion_verifier_ || !install)
            return fail(error, "promotion requires current authenticated approval and a verified worker artifact registrar");
        if (published_name_conflict(c.name, c.content_sha256))
            return fail(error, "a different promoted tool already owns this name");
        snapshot = c; check = promotion_verifier_; check_fixture = fixture_verifier_; check_run = replay_verifier_; check_review = review_verifier_; epoch = verification_epoch_;
        if (!commit_locked([&] { it->second.state = candidate_state::promoting; }, error)) return false;
    }
    std::string reason; json receipt;
    try {
        if (!verify_replay_chain(snapshot, check_fixture, check_run, reason) || !verify_review_chain(snapshot, check_review, reason)) {
            if (reason.empty()) reason = "current replay/review authentication failed";
        } else if (!install(snapshot, receipt, reason)) { if (reason.empty()) reason = "artifact registration failed"; }
        else if (!binding(snapshot, receipt) || receipt.value("replay_receipts_sha256", std::string()) != replay_receipts_hash(snapshot) ||
                receipt.value("review_receipt_sha256", std::string()) != durable::sha256(snapshot.review_receipt.dump()) ||
                receipt.value("artifact_sha256", std::string()) != snapshot.replay_receipts.at(0).value("artifact_sha256", std::string()))
            reason = "promotion receipt differs from the reviewed immutable replay artifact";
        else if (!check(snapshot, receipt, reason) && reason.empty()) reason = "artifact registration receipt authentication failed";
    } catch (...) { reason = "artifact registrar or verifier raised an exception"; }
    const bool promoted = finish(snapshot, candidate_state::promoting, candidate_state::promoted, epoch, reason,
            [&](candidate & c) { c.promotion_receipt = receipt; c.promoted_ms = now_ms(); }, error);
    // The registry entry is published only after the durable promotion commit,
    // so a failed transition never leaves a model-visible half-promotion.
    if (promoted) publish_promoted(snapshot, receipt);
    return promoted;
}
bool evolution_loop::recover_interrupted(const std::string & id, const json & receipt, std::string * error) {
    candidate snapshot; recovery_verifier check; uint64_t epoch;
    {
        std::lock_guard<std::mutex> lock(mu_); std::shared_ptr<void> writer;
        if (!begin_locked(writer, error)) return false; const auto it = candidates_.find(id);
        if (it == candidates_.end() || !recovery_verifier_ ||
                (it->second.state != candidate_state::replaying && it->second.state != candidate_state::reviewing && it->second.state != candidate_state::promoting))
            return fail(error, "recovery requires an interrupted transition and trusted worker reconciliation");
        snapshot = it->second; check = recovery_verifier_; epoch = verification_epoch_;
    }
    std::string reason;
    try {
        if (!binding(snapshot, receipt) || !receipt.contains("worker_stopped") || !receipt.at("worker_stopped").is_boolean() ||
                receipt.at("worker_stopped") != true || receipt.value("interrupted_state", std::string()) != state_name(snapshot.state))
            return fail(error, "recovery receipt does not prove the exact interrupted worker stopped");
        if (!check(snapshot, receipt, reason)) return fail(error, reason.empty() ? "worker reconciliation authentication failed" : reason);
    } catch (...) { return fail(error, "worker reconciliation verifier raised an exception"); }
    return finish(snapshot, snapshot.state, candidate_state::discovered, epoch, "",
            [](candidate & c) { clear_proofs(c); c.replay_detail = "interrupted transition reconciled; fresh replay required"; }, error);
}
bool evolution_loop::get_promoted(const std::string & id, candidate & out, std::string * error) const {
    candidate snapshot; fixture_verifier check_fixture; replay_verifier check_run; review_verifier check_review; promotion_verifier check;
    uint64_t epoch;
    {
        std::lock_guard<std::mutex> lock(mu_); std::shared_ptr<void> writer;
        if (!begin_locked(writer, error)) return false; const auto it = candidates_.find(id);
        if (it == candidates_.end() || it->second.state != candidate_state::promoted || !promotion_verifier_)
            return fail(error, "tool is not promoted with a trusted artifact verifier");
        snapshot = it->second; check_fixture = fixture_verifier_; check_run = replay_verifier_; check_review = review_verifier_;
        check = promotion_verifier_; epoch = verification_epoch_;
    }
    std::string reason;
    try {
        if (!verify_replay_chain(snapshot, check_fixture, check_run, reason) || !verify_review_chain(snapshot, check_review, reason))
            return fail(error, reason);
        const auto & receipt = snapshot.promotion_receipt;
        if (!binding(snapshot, receipt) || receipt.value("replay_receipts_sha256", std::string()) != replay_receipts_hash(snapshot) ||
                receipt.value("review_receipt_sha256", std::string()) != durable::sha256(snapshot.review_receipt.dump()) ||
                receipt.value("artifact_sha256", std::string()) != snapshot.replay_receipts.at(0).value("artifact_sha256", std::string()))
            return fail(error, "stored promotion receipt binding differs");
        if (!check(snapshot, receipt, reason)) return fail(error, reason.empty() ? "current artifact authentication failed" : reason);
    } catch (...) { return fail(error, "stored proof verifier raised an exception"); }
    std::lock_guard<std::mutex> lock(mu_); std::shared_ptr<void> writer;
    if (!begin_locked(writer, error)) return false; const auto it = candidates_.find(id);
    if (verification_epoch_ != epoch || it == candidates_.end() || it->second.state != candidate_state::promoted ||
            it->second.content_sha256 != snapshot.content_sha256 || it->second.promotion_receipt != snapshot.promotion_receipt)
        return fail(error, "candidate or trusted verifier policy changed during invocation preflight");
    out = snapshot; return true;
}
bool evolution_loop::get(const std::string & id, candidate & out) const {
    std::lock_guard<std::mutex> lock(mu_); std::shared_ptr<void> writer;
    if (!begin_locked(writer, nullptr)) return false; const auto it = candidates_.find(id);
    if (it == candidates_.end()) return false; out = it->second; return true;
}
json evolution_loop::list() const {
    std::lock_guard<std::mutex> lock(mu_); std::shared_ptr<void> writer; std::string error;
    if (!begin_locked(writer, &error)) return {{"healthy", false}, {"error", error}, {"count", 0}, {"candidates", json::array()}};
    json rows = json::array(); for (const auto & kv : candidates_) rows.push_back(kv.second.to_json());
    return {{"count", rows.size()}, {"candidates", rows}, {"healthy", true}};
}
size_t evolution_loop::size() const {
    std::lock_guard<std::mutex> lock(mu_); std::shared_ptr<void> writer;
    if (!begin_locked(writer, nullptr)) return 0; return candidates_.size();
}
evolution_loop::republish_report evolution_loop::republish_promoted() {
    republish_report report;
    std::vector<std::string> ids;
    {
        std::lock_guard<std::mutex> lock(mu_); std::shared_ptr<void> writer;
        if (!begin_locked(writer, &report.error)) return report;
        for (const auto & kv : candidates_) if (kv.second.state == candidate_state::promoted) ids.push_back(kv.first);
    }
    for (const auto & id : ids) {
        candidate value; std::string reason;
        // The durable state is a manifest entry, never authority: the whole
        // stored proof chain is reauthenticated against the current verifiers.
        if (!get_promoted(id, value, &reason)) {
            report.skipped.push_back({id, reason.empty() ? std::string("promotion proof did not authenticate") : reason});
            continue;
        }
        promoted_tool existing;
        if (get_promoted_tool(value.name, existing) && existing.content_sha256 != value.content_sha256) {
            report.skipped.push_back({id, "a different promoted tool already owns the name " + value.name});
            continue;
        }
        publish_promoted(value, value.promotion_receipt);
        if (!get_promoted_tool(value.name, existing) || existing.content_sha256 != value.content_sha256) {
            report.skipped.push_back({id, "registry name was taken by a different promoted tool"});
            continue;
        }
        report.published.push_back(id);
    }
    return report;
}
std::vector<promoted_tool> list_promoted_tools() {
    std::lock_guard<std::mutex> lock(promoted_mu());
    std::vector<promoted_tool> out;
    out.reserve(promoted_tools().size());
    for (const auto & kv : promoted_tools()) out.push_back(kv.second);
    return out;
}
bool get_promoted_tool(const std::string & name, promoted_tool & out) {
    std::lock_guard<std::mutex> lock(promoted_mu());
    const auto it = promoted_tools().find(name);
    if (it == promoted_tools().end()) return false;
    out = it->second; return true;
}
json promoted_tool_declarations() {
    json out = json::array();
    for (const auto & tool : list_promoted_tools())
        out.push_back({{"type", "function"}, {"function", {{"name", tool.name}, {"description", tool.description},
                {"parameters", tool.parameters}}}});
    return out;
}
void clear_promoted_tools_for_tests() {
    std::lock_guard<std::mutex> lock(promoted_mu());
    promoted_tools().clear();
}
} // namespace server_tool_evolution
