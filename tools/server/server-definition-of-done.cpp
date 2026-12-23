#include "server-definition-of-done.h"
#include "server-skill-storage.h"

#include <algorithm>
#include <chrono>
#include <set>

namespace server_definition_of_done {

namespace {

int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
}

bool reviewer_role(const std::string & role) {
    return role == "reviewer" || role == "argus.reviewer" || role == "argus:reviewer";
}

// Constant-time-ish comparison so a credential check does not leak a prefix.
bool same_credential(const std::string & a, const std::string & b) {
    if (a.size() != b.size()) return false;
    unsigned char diff = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        diff |= static_cast<unsigned char>(a[i] ^ b[i]);
    }
    return diff == 0;
}

std::string clip(const std::string & text, size_t max_chars) {
    if (text.size() <= max_chars) return text;
    std::string out = text.substr(0, max_chars);
    while (!out.empty() && (static_cast<unsigned char>(out.back()) & 0xC0) == 0x80) out.pop_back();
    return out + "...";
}

} // namespace

const char * verdict_name(verdict value) {
    switch (value) {
        case verdict::pending:    return "pending";
        case verdict::incomplete: return "incomplete";
        case verdict::complete:   return "complete";
    }
    return "pending";
}

const char * criterion_state_name(criterion_state value) {
    switch (value) {
        case criterion_state::pending:  return "pending";
        case criterion_state::verified: return "verified";
        case criterion_state::failed:   return "failed";
        case criterion_state::waived:   return "waived";
    }
    return "pending";
}

bool parse_criterion_state(const std::string & text, criterion_state & out) {
    if (text == "verified" || text == "complete" || text == "pass" || text == "passed") {
        out = criterion_state::verified;
        return true;
    }
    if (text == "failed" || text == "incomplete" || text == "fail") {
        out = criterion_state::failed;
        return true;
    }
    if (text == "waived" || text == "waive") {
        out = criterion_state::waived;
        return true;
    }
    if (text == "pending" || text == "reset") {
        out = criterion_state::pending;
        return true;
    }
    return false;
}

namespace {
namespace durable = server_skill_storage;
using json = nlohmann::json;
json record_json(const verdict_record & r) {
    json criteria = json::array(), evidence = json::array(), verdicts = json::array();
    for (const auto & c : r.criteria) criteria.push_back({{"id", c.id}, {"text", c.text}, {"required", c.required}});
    for (const auto & e : r.evidence) evidence.push_back({{"criterion_id", e.criterion_id}, {"kind", e.kind}, {"digest", e.digest}, {"detail", e.detail}});
    for (const auto & item : r.criterion_verdicts) {
        verdicts.push_back({{"criterion_id", item.first}, {"state", int(item.second.state)},
                {"source", item.second.source}, {"who", item.second.who},
                {"reason", item.second.reason}, {"updated_ms", item.second.updated_ms}});
    }
    return {{"task_id", r.task_id}, {"profile_id", r.profile_id}, {"conversation_id", r.conversation_id}, {"branch_id", r.branch_id}, {"criteria", criteria}, {"evidence", evidence}, {"state", int(r.state)},
            {"criterion_verdicts", verdicts},
            {"verifier", r.verifier}, {"verifier_identity", r.verifier_identity}, {"reason", r.reason}, {"updated_ms", r.updated_ms}};
}
void exact_fields(const json & value, std::initializer_list<const char *> keys) {
    durable::require(value.is_object() && value.size() == keys.size(), "unexpected DoD record fields");
    for (auto key : keys) durable::require(value.contains(key), "missing DoD record field");
}
verdict_record read_record(const json & j) {
    durable::require(j.is_object(), "invalid DoD record");
    const bool scoped_schema = j.contains("profile_id") || j.contains("conversation_id") || j.contains("branch_id");
    // Per-criterion verdicts were added after the first schema. A record
    // without them is a valid earlier record and reads as "no explicit
    // verdicts"; evidence decides each criterion exactly as before.
    json normalized = j;
    if (!normalized.contains("criterion_verdicts")) normalized["criterion_verdicts"] = json::array();
    if (scoped_schema) exact_fields(normalized, {"task_id", "profile_id", "conversation_id", "branch_id", "criteria", "evidence", "state", "criterion_verdicts", "verifier", "verifier_identity", "reason", "updated_ms"});
    else exact_fields(normalized, {"task_id", "criteria", "evidence", "state", "criterion_verdicts", "verifier", "verifier_identity", "reason", "updated_ms"});
    verdict_record r;
    r.task_id = j.at("task_id").get<std::string>();
    if (scoped_schema) {
        r.profile_id = j.at("profile_id").get<std::string>(); r.conversation_id = j.at("conversation_id").get<std::string>();
        r.branch_id = j.at("branch_id").get<std::string>();
        durable::require(r.profile_id.size() <= 256 && r.conversation_id.size() <= 256 && r.branch_id.size() <= 256 &&
                ((r.profile_id.empty() && r.conversation_id.empty() && r.branch_id.empty()) ||
                 (!r.profile_id.empty() && !r.conversation_id.empty() &&
                  (!r.branch_id.empty() || r.profile_id == "argus"))), "invalid DoD owner scope");
    }
    r.verifier = j.at("verifier").get<std::string>(); r.verifier_identity = j.at("verifier_identity").get<std::string>();
    r.reason = j.at("reason").get<std::string>(); r.updated_ms = j.at("updated_ms").get<int64_t>();
    durable::require(!r.task_id.empty() && r.task_id.size() <= 256 && r.verifier.size() <= 128 &&
            r.verifier_identity.size() <= 256 && r.reason.size() <= 515 && r.updated_ms >= 0, "invalid DoD record bounds");
    durable::require(j.at("state").is_number_integer(), "invalid DoD verdict type");
    const int state = j.at("state").get<int>();
    durable::require(state >= 0 && state <= 2, "invalid DoD verdict"); r.state = verdict(state);
    const auto & cs = j.at("criteria"); const auto & es = j.at("evidence");
    durable::require(cs.is_array() && !cs.empty() && cs.size() <= gate::max_criteria && es.is_array() && es.size() <= gate::max_evidence,
                     "invalid DoD criteria/evidence count");
    std::set<std::string> ids, covered; std::set<std::pair<std::string, std::string>> seen;
    for (const auto & c : cs) {
        exact_fields(c, {"id", "text", "required"});
        criterion item{c.at("id").get<std::string>(), c.at("text").get<std::string>(), c.at("required").get<bool>()};
        durable::require(!item.id.empty() && item.id.size() <= 128 && item.text.size() <= 4096 && ids.insert(item.id).second, "invalid DoD criterion");
        r.criteria.push_back(std::move(item));
    }
    for (const auto & e : es) {
        exact_fields(e, {"criterion_id", "kind", "digest", "detail"});
        evidence item{e.at("criterion_id").get<std::string>(), e.at("kind").get<std::string>(),
                      e.at("digest").get<std::string>(), e.at("detail").get<std::string>()};
        durable::require(ids.count(item.criterion_id) && !item.digest.empty() && item.digest.size() <= 512 && item.detail.size() <= 4096 &&
                (item.kind == "test" || item.kind == "artifact" || item.kind == "review" || item.kind == "measurement") &&
                seen.insert({item.criterion_id, item.digest}).second, "invalid DoD evidence");
        covered.insert(item.criterion_id); r.evidence.push_back(std::move(item));
    }
    const auto & vs = normalized.at("criterion_verdicts");
    durable::require(vs.is_array() && vs.size() <= gate::max_criteria, "invalid DoD criterion verdict count");
    std::set<std::string> verdict_ids;
    for (const auto & v : vs) {
        exact_fields(v, {"criterion_id", "state", "source", "who", "reason", "updated_ms"});
        const std::string id = v.at("criterion_id").get<std::string>();
        durable::require(ids.count(id) && verdict_ids.insert(id).second,
                "DoD criterion verdict names an unknown or duplicate criterion");
        durable::require(v.at("state").is_number_integer() && v.at("updated_ms").is_number_integer(),
                "invalid DoD criterion verdict state");
        const int state = v.at("state").get<int>();
        durable::require(state >= 0 && state <= 3, "invalid DoD criterion verdict state");
        criterion_verdict item;
        item.state = criterion_state(state);
        item.source = v.at("source").get<std::string>();
        item.who = v.at("who").get<std::string>();
        item.reason = v.at("reason").get<std::string>();
        item.updated_ms = v.at("updated_ms").get<int64_t>();
        durable::require(item.source.size() <= 64 && item.who.size() <= 256 &&
                item.reason.size() <= 512 && item.updated_ms >= 0,
                "invalid DoD criterion verdict bounds");
        r.criterion_verdicts.emplace(id, std::move(item));
    }
    if (r.state == verdict::pending) durable::require(r.verifier.empty() && r.verifier_identity.empty(), "pending DoD has a verifier");
    else durable::require(!r.verifier.empty(), "verified DoD lacks verifier");
    if (r.state == verdict::complete) for (const auto & c : r.criteria)
        durable::require(!c.required || covered.count(c.id), "completed DoD lacks evidence");
    return r;
}
void load_store(const std::filesystem::path & path, std::map<std::string, verdict_record> & records,
        uint64_t & revision, std::string & hash) {
        if (std::filesystem::exists(path)) {
            const auto bytes = durable::read(path, 4 * 1024 * 1024); const auto doc = json::parse(bytes);
            exact_fields(doc, {"payload", "sha256"}); const auto & payload = doc.at("payload");
            durable::require(doc.at("sha256").is_string() && doc.at("sha256") == durable::sha256(payload.dump()), "DoD checksum mismatch");
            exact_fields(payload, {"schema", "revision", "records"});
            durable::require(payload.at("schema").is_number_integer() && payload.at("schema") == 1 &&
                    payload.at("revision").is_number_unsigned() && payload.at("records").is_array() &&
                    payload.at("records").size() <= gate::max_tasks, "invalid DoD store");
            revision = payload.at("revision").get<uint64_t>();
            for (const auto & value : payload.at("records")) {
                auto r = read_record(value); durable::require(records.emplace(r.task_id, r).second, "duplicate DoD task");
            }
            hash = durable::sha256(bytes);
        }
}
} // namespace

bool gate::storage_current_locked(std::string * error, bool writer_held) const {
    try {
        durable::require(store_healthy_, store_error_.empty() ? "DoD store unavailable" : store_error_.c_str());
        if (!store_path_.empty()) {
            const auto path = std::filesystem::u8path(store_path_);
            // Readers participate in the same short OS lock as commits. In
            // particular, Windows read handles must not race an atomic rename.
            std::unique_ptr<durable::writer_lock> writer;
            if (!writer_held) {
                try { writer = std::make_unique<durable::writer_lock>(path.parent_path()); }
                catch (const std::exception & ex) { if (error) *error = ex.what(); return false; }
            }
            const bool exists = std::filesystem::exists(path);
            const auto current = exists ? durable::sha256(durable::read(path, 4 * 1024 * 1024)) : std::string();
            if (current != store_hash_) {
                // External commits are normal across workers. Revalidate the
                // complete snapshot under the same OS writer lock, retaining
                // this process's private credentials and minted principals.
                durable::require(std::filesystem::exists(path), "DoD store disappeared");
                std::map<std::string, verdict_record> records; uint64_t revision = 0; std::string hash;
                load_store(path, records, revision, hash);
                records_ = std::move(records); revision_ = std::max(revision_, revision); store_hash_ = hash;
            }
        }
        return true;
    } catch (const std::exception & ex) {
        store_healthy_ = false; store_error_ = ex.what(); if (error) *error = store_error_; return false;
    }
}

bool gate::persist_locked(std::string * error) {
    if (store_path_.empty()) return store_healthy_;
    try {
        const auto path = std::filesystem::u8path(store_path_);
        if (!storage_current_locked(error, true)) return false;
        json rows = json::array(); for (const auto & item : records_) rows.push_back(record_json(item.second));
        const json payload = {{"schema", 1}, {"revision", revision_}, {"records", rows}};
        const std::string bytes = json{{"payload", payload}, {"sha256", durable::sha256(payload.dump())}}.dump() + "\n";
        durable::require(bytes.size() <= 4 * 1024 * 1024, "DoD store exceeds bound");
        durable::write_atomic(path, bytes);
        durable::require(durable::read(path, 4 * 1024 * 1024) == bytes, "DoD store readback mismatch");
        store_hash_ = durable::sha256(bytes); return true;
    } catch (const std::exception & ex) {
        store_healthy_ = false; store_error_ = ex.what(); if (error) *error = store_error_; return false;
    }
}

bool gate::open(const std::string & file_path, std::string * error) {
    std::lock_guard<std::mutex> lock(mutex_);
    try {
        durable::require(!file_path.empty(), "empty DoD store path");
        const auto path = std::filesystem::absolute(std::filesystem::u8path(file_path)).lexically_normal();
        durable::writer_lock writer(path.parent_path());
        std::map<std::string, verdict_record> records; uint64_t revision = 0; std::string hash;
        load_store(path, records, revision, hash);
        records_ = std::move(records); events_.clear(); revision_ = revision;
        store_path_ = path.u8string(); store_hash_ = hash; store_healthy_ = true; store_error_.clear();
        ++credential_generation_; // a reopened store requires fresh authentication
        return true;
    } catch (const std::exception & ex) {
        store_healthy_ = false; store_error_ = ex.what(); if (error) *error = store_error_; return false;
    }
}

json gate::storage_status() const {
    std::lock_guard<std::mutex> lock(mutex_);
    const bool current = storage_current_locked();
    return {{"enabled", !store_path_.empty()}, {"healthy", current}, {"error", store_error_}, {"records", records_.size()}};
}

void gate::record_event_locked(const std::string & kind, const std::string & task_id,
        const nlohmann::json & detail) {
    if (policy_.emit_progress_events) {
        events_.push_back({{"kind", kind}, {"task_id", task_id}, {"detail", detail},
                {"timestamp_ms", now_ms()}});
        while (events_.size() > max_events) events_.erase(events_.begin());
    }
    // Any recorded transition (declaration, verification, refusal) is a state
    // change that step-level loop detection can observe as progress, whether
    // or not the event ring is enabled.
    ++revision_;
}

void gate::set_policy(const policy & value) {
    std::lock_guard<std::mutex> lock(mutex_);
    policy_ = value;
    policy_.max_criteria = std::clamp<size_t>(policy_.max_criteria, 1, max_criteria);
}

gate::policy gate::get_policy() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return policy_;
}

bool gate::declare(const std::string & task_id, const std::vector<criterion> & criteria,
        std::string * error) {
    return declare(task_id, criteria, "", "", "", error);
}

bool gate::declare(const std::string & task_id, const std::vector<criterion> & criteria,
        const std::string & profile, const std::string & conversation, const std::string & branch, std::string * error) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::unique_ptr<durable::writer_lock> writer;
    try { if (!store_path_.empty()) writer = std::make_unique<durable::writer_lock>(std::filesystem::u8path(store_path_).parent_path()); }
    catch (const std::exception & ex) { if (error) *error = ex.what(); return false; }
    if (!storage_current_locked(error, true)) return false;
    const auto records = records_; const auto events = events_; const auto revision = revision_;
    if (!declare_locked(task_id, criteria, profile, conversation, branch, error)) return false;
    if (persist_locked(error)) return true;
    records_ = records; events_ = events; revision_ = revision;
    return false;
}

bool gate::declare_locked(const std::string & task_id, const std::vector<criterion> & criteria,
        const std::string & profile, const std::string & conversation, const std::string & branch, std::string * error) {
    if (profile.size() > 256 || conversation.size() > 256 || branch.size() > 256 ||
            !((profile.empty() && conversation.empty() && branch.empty()) ||
              (!profile.empty() && !conversation.empty() && (!branch.empty() || profile == "argus")))) {
        if (error) *error = "invalid task owner scope";
        return false;
    }
    if (task_id.empty() || task_id.size() > 256) {
        if (error) *error = "task_id must be 1..256 bytes";
        return false;
    }
    if (criteria.empty() || criteria.size() > policy_.max_criteria) {
        if (error) *error = "criteria must have 1.." + std::to_string(policy_.max_criteria) + " entries";
        return false;
    }
    std::set<std::string> ids;
    for (const auto & c : criteria) {
        if (c.id.empty() || c.id.size() > 128 || c.text.size() > 4096) {
            if (error) *error = "criterion id must be 1..128 bytes";
            return false;
        }
        if (!ids.insert(c.id).second) {
            if (error) *error = "duplicate criterion id: " + c.id;
            return false;
        }
    }
    auto it = records_.find(task_id);
    if (it == records_.end()) {
        if (records_.size() >= max_tasks) {
            if (error) *error = "definition-of-done task limit reached";
            return false;
        }
        verdict_record record;
        record.task_id = task_id;
        record.profile_id = profile; record.conversation_id = conversation; record.branch_id = branch;
        record.criteria = criteria;
        record.updated_ms = now_ms();
        records_.emplace(task_id, std::move(record));
        record_event_locked("declared", task_id, {{"criteria", criteria.size()}});
        return true;
    }
    verdict_record & record = it->second;
    if (record.profile_id != profile || record.conversation_id != conversation || record.branch_id != branch) {
        if (error) *error = "task owner scope differs from its declaration";
        return false;
    }
    bool same = record.criteria.size() == criteria.size();
    for (size_t i = 0; same && i < criteria.size(); ++i) {
        same = record.criteria[i].id == criteria[i].id &&
               record.criteria[i].text == criteria[i].text &&
               record.criteria[i].required == criteria[i].required;
    }
    if (same) return true;
    if (record.state == verdict::complete) {
        if (error) *error = "a completed definition of done cannot be re-declared";
        return false;
    }
    record.criteria = criteria;
    record.evidence.clear();
    record.criterion_verdicts.clear();
    record.state = verdict::pending;
    record.verifier.clear();
    record.verifier_identity.clear();
    record.reason.clear();
    record.updated_ms = now_ms();
    record_event_locked("redeclared", task_id, {{"criteria", criteria.size()}});
    return true;
}

bool gate::declared(const std::string & task_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    // Do not let a stale/failed store be interpreted as an undeclared task.
    if (!storage_current_locked()) return true;
    return records_.count(task_id) != 0;
}

bool gate::set_credential(const std::string & credential, const std::string & role,
        const std::string & identity, std::string * error) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (credential.empty() || role.empty()) {
        if (error) *error = "credential and role must be non-empty";
        return false;
    }
    if (credential.size() > 512 || role.size() > 128 || identity.size() > 256) {
        if (error) *error = "credential, role or identity exceeds the bound";
        return false;
    }
    credentials_[credential] = {role, identity};
    ++credential_generation_;
    return true;
}

void gate::clear_credentials() {
    std::lock_guard<std::mutex> lock(mutex_);
    credentials_.clear();
    ++credential_generation_;
}

size_t gate::credential_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return credentials_.size();
}

principal gate::authenticate(const std::string & credential) const {
    if (credential.empty()) return {};
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto & item : credentials_) {
        if (same_credential(item.first, credential)) {
            principal result(item.second.first, item.second.second, "server-credential");
            result.owner_ = principal_owner_;
            result.generation_ = credential_generation_;
            return result;
        }
    }
    return {};
}

bool gate::verify_locked(const std::string & task_id, const principal & verifier,
        const std::vector<evidence> & evidence, verdict outcome, const std::string & reason,
        std::string & error) {
    auto it = records_.find(task_id);
    if (it == records_.end()) {
        error = "no definition of done declared for " + task_id;
        return false;
    }
    verdict_record record = it->second;
    if (!verifier || verifier.owner_ != principal_owner_ || verifier.generation_ != credential_generation_) {
        error = "an authenticated principal is required to verify a definition of done";
        record_event_locked("verification_refused", task_id, {{"reason", "unauthenticated"}});
        return false;
    }
    if (policy_.require_reviewer && !reviewer_role(verifier.role())) {
        error = "only the reviewer role may verify a definition of done (got " +
                clip(verifier.role(), 64) + ")";
        record_event_locked("verification_refused", task_id,
                {{"verifier", clip(verifier.role(), 64)}, {"reason", "not_reviewer"}});
        return false;
    }
    if (record.state == verdict::complete) {
        error = "definition of done is already complete";
        return false;
    }
    if (outcome != verdict::complete && outcome != verdict::incomplete) {
        error = "verification needs a complete or incomplete verdict";
        return false;
    }
    if (evidence.size() > max_evidence) {
        error = "evidence exceeds the bound";
        return false;
    }
    // Merge evidence by (criterion, digest); duplicates are not double counted.
    std::set<std::pair<std::string, std::string>> seen;
    for (const auto & e : record.evidence) seen.insert({e.criterion_id, e.digest});
    for (const auto & e : evidence) {
        if (e.criterion_id.empty() || e.digest.empty() || e.criterion_id.size() > 128 ||
                e.digest.size() > 512 || e.detail.size() > 4096 ||
                (e.kind != "test" && e.kind != "artifact" && e.kind != "review" && e.kind != "measurement") ||
                std::none_of(record.criteria.begin(), record.criteria.end(), [&](const criterion & c) { return c.id == e.criterion_id; })) {
            error = "evidence needs a criterion_id and a digest";
            return false;
        }
        if (seen.insert({e.criterion_id, e.digest}).second) record.evidence.push_back(e);
        else {
            const auto prior = std::find_if(record.evidence.begin(), record.evidence.end(),
                    [&](const server_definition_of_done::evidence & item) {
                        return item.criterion_id == e.criterion_id && item.digest == e.digest;
                    });
            if (prior->kind != e.kind || prior->detail != e.detail) {
                error = "evidence identity already names different content";
                return false;
            }
        }
    }
    if (record.evidence.size() > max_evidence) {
        error = "merged evidence exceeds the bound";
        return false;
    }
    if (outcome == verdict::complete) {
        std::vector<std::string> missing;
        for (const auto & c : record.criteria) {
            if (!c.required) continue;
            const bool covered = std::any_of(record.evidence.begin(), record.evidence.end(),
                    [&](const server_definition_of_done::evidence & e) {
                        return e.criterion_id == c.id && !e.digest.empty();
                    });
            if (!covered) missing.push_back(c.id);
        }
        if (!missing.empty()) {
            error = "required criteria have no verified evidence: ";
            for (size_t i = 0; i < missing.size(); ++i) {
                if (i) error += ", ";
                error += missing[i];
            }
            record_event_locked("verification_refused", task_id,
                    {{"reason", "missing_evidence"}, {"missing", missing}});
            return false;
        }
    }
    record.state = outcome;
    record.verifier = verifier.role();
    record.verifier_identity = verifier.identity();
    record.reason = clip(reason, 512);
    record.updated_ms = now_ms();
    // The overall verdict decomposes into per-criterion state so the gate, the
    // feedback and the board see one coherent picture. An owner waiver is
    // above the reviewer and is never overwritten here.
    const std::string who = verifier.identity().empty()
            ? verifier.role() : verifier.role() + ":" + verifier.identity();
    for (const auto & c : record.criteria) {
        if (!c.required) continue;
        auto & entry = record.criterion_verdicts[c.id];
        if (entry.state == criterion_state::waived) continue;
        entry.state = outcome == verdict::complete ? criterion_state::verified : criterion_state::failed;
        entry.source = "reviewer";
        entry.who = who;
        entry.reason = clip(reason, 512);
        entry.updated_ms = record.updated_ms;
    }
    it->second = record;
    record_event_locked("verified", task_id,
            {{"verdict", verdict_name(outcome)}, {"verifier", verifier.role()},
             {"verifier_identity", verifier.identity()}, {"auth_source", verifier.source()},
             {"evidence", record.evidence.size()}});
    return true;
}

bool gate::verify(const std::string & task_id, const principal & verifier,
        const std::vector<evidence> & evidence, verdict outcome,
        const std::string & reason, std::string * error) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::unique_ptr<durable::writer_lock> writer;
    try { if (!store_path_.empty()) writer = std::make_unique<durable::writer_lock>(std::filesystem::u8path(store_path_).parent_path()); }
    catch (const std::exception & ex) { if (error) *error = ex.what(); return false; }
    if (!storage_current_locked(error, true)) return false;
    const auto records = records_; const auto events = events_; const auto revision = revision_;
    std::string local;
    const bool ok = verify_locked(task_id, verifier, evidence, outcome, reason, local);
    if (!ok && error) *error = local;
    if (!ok) return false;
    if (persist_locked(error)) return true;
    records_ = records; events_ = events; revision_ = revision;
    return false;
}

bool gate::self_attest(const std::string & task_id, const std::string & executor_role,
        const std::vector<evidence> & evidence, const std::string & reason, std::string * error) {
    (void) evidence;
    (void) reason;
    std::lock_guard<std::mutex> lock(mutex_);
    record_event_locked("self_attestation_refused", task_id,
            {{"executor", clip(executor_role, 64)}});
    if (error) *error = "the executor cannot attest its own definition of done";
    return false;
}

bool gate::can_complete(const std::string & task_id, std::string & reason) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!storage_current_locked(&reason)) return false;
    const auto it = records_.find(task_id);
    if (it == records_.end()) {
        reason.clear();
        return true; // no DoD declared: the path is unchanged
    }
    const auto & record = it->second;
    const auto summary = summarize_locked(record);
    if (summary.satisfied == summary.required) {
        reason.clear();
        return true;
    }
    reason = "definition of done is " + std::string(verdict_name(record.state)) +
            " (" + std::to_string(summary.satisfied) + "/" + std::to_string(summary.required) +
            " required criteria verified";
    if (!summary.unsatisfied.empty()) {
        reason += "; unverified: ";
        const size_t shown = std::min<size_t>(summary.unsatisfied.size(), 8);
        for (size_t i = 0; i < shown; ++i) {
            if (i) reason += ", ";
            reason += summary.unsatisfied[i];
        }
        if (summary.unsatisfied.size() > shown) reason += ", ...";
    }
    reason += ")";
    return false;
}

criterion_summary gate::summarize_locked(const verdict_record & record) const {
    criterion_summary out;
    std::set<std::string> covered;
    for (const auto & e : record.evidence) covered.insert(e.criterion_id);
    for (const auto & c : record.criteria) {
        if (!c.required) continue;
        ++out.required;
        bool satisfied = false;
        const auto explicit_verdict = record.criterion_verdicts.find(c.id);
        if (explicit_verdict != record.criterion_verdicts.end()) {
            switch (explicit_verdict->second.state) {
                case criterion_state::verified: satisfied = true; ++out.verified; break;
                case criterion_state::waived:   satisfied = true; ++out.waived; break;
                case criterion_state::failed:   ++out.failed; break;
                case criterion_state::pending:
                    satisfied = covered.count(c.id) != 0;
                    if (satisfied) ++out.verified; else ++out.pending;
                    break;
            }
        } else if (covered.count(c.id)) {
            satisfied = true;
            ++out.verified;
        } else {
            ++out.pending;
        }
        if (satisfied) ++out.satisfied;
        else out.unsatisfied.push_back(c.id);
    }
    return out;
}

bool gate::task_open_locked(const verdict_record & record) const {
    const auto summary = summarize_locked(record);
    return summary.required != 0 && summary.satisfied != summary.required;
}

criterion_summary gate::criterion_progress(const std::string & task_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    storage_current_locked();
    const auto it = records_.find(task_id);
    return it == records_.end() ? criterion_summary{} : summarize_locked(it->second);
}

bool gate::apply_criterion_verdicts_locked(const std::string & task_id,
        const std::vector<std::pair<std::string, criterion_state>> & verdicts,
        const std::string & source, const std::string & who,
        const std::string & reason, std::string & error) {
    auto it = records_.find(task_id);
    if (it == records_.end()) {
        error = "no definition of done declared for " + clip(task_id, 128);
        return false;
    }
    std::set<std::string> ids;
    for (const auto & c : it->second.criteria) ids.insert(c.id);
    std::set<std::string> touched;
    verdict_record record = it->second;
    const int64_t stamp = now_ms();
    for (const auto & item : verdicts) {
        if (!ids.count(item.first)) {
            error = "unknown criterion id: " + clip(item.first, 128);
            return false;
        }
        if (!touched.insert(item.first).second) {
            error = "duplicate criterion id: " + clip(item.first, 128);
            return false;
        }
        if (static_cast<int>(item.second) < 0 || static_cast<int>(item.second) > 3) {
            error = "invalid criterion verdict";
            return false;
        }
        criterion_verdict & entry = record.criterion_verdicts[item.first];
        entry.state = item.second;
        entry.source = source;
        entry.who = who;
        entry.reason = reason;
        entry.updated_ms = stamp;
    }
    it->second = std::move(record);
    return true;
}

bool gate::record_criterion_verdicts(const std::string & task_id,
        const std::vector<std::pair<std::string, criterion_state>> & verdicts,
        const std::string & source, const std::string & who,
        const std::string & reason, std::string * error) {
    if (source.empty() || source.size() > 64) {
        if (error) *error = "source must be 1..64 bytes";
        return false;
    }
    if (who.empty() || who.size() > 256) {
        if (error) *error = "who must be 1..256 bytes";
        return false;
    }
    if (reason.size() > 512) {
        if (error) *error = "reason is bounded to 512 bytes";
        return false;
    }
    if (verdicts.empty()) {
        if (error) *error = "at least one criterion verdict is required";
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    std::unique_ptr<durable::writer_lock> writer;
    try { if (!store_path_.empty()) writer = std::make_unique<durable::writer_lock>(std::filesystem::u8path(store_path_).parent_path()); }
    catch (const std::exception & ex) { if (error) *error = ex.what(); return false; }
    if (!storage_current_locked(error, true)) return false;
    const auto records = records_; const auto events = events_; const auto revision = revision_;
    std::string local;
    if (!apply_criterion_verdicts_locked(task_id, verdicts, source, who, reason, local)) {
        if (error) *error = local;
        return false;
    }
    record_event_locked("criterion_verdicts_recorded", task_id,
            {{"source", source}, {"who", who}, {"verdicts", verdicts.size()}});
    if (persist_locked(error)) return true;
    records_ = records; events_ = events; revision_ = revision;
    return false;
}

bool gate::override_criterion(const std::string & task_id, const std::string & criterion_id,
        criterion_state state, const std::string & who, const std::string & reason,
        std::string * error) {
    if (who.empty() || who.size() > 256) {
        if (error) *error = "who must be 1..256 bytes";
        return false;
    }
    if (reason.empty() || reason.size() > 512) {
        if (error) *error = "reason must be 1..512 bytes";
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    std::unique_ptr<durable::writer_lock> writer;
    try { if (!store_path_.empty()) writer = std::make_unique<durable::writer_lock>(std::filesystem::u8path(store_path_).parent_path()); }
    catch (const std::exception & ex) { if (error) *error = ex.what(); return false; }
    if (!storage_current_locked(error, true)) return false;
    const auto records = records_; const auto events = events_; const auto revision = revision_;
    std::string local;
    if (!apply_criterion_verdicts_locked(task_id, {{criterion_id, state}},
            "owner_override", who, reason, local)) {
        if (error) *error = local;
        return false;
    }
    record_event_locked("criterion_overridden", task_id,
            {{"criterion_id", criterion_id}, {"verdict", criterion_state_name(state)},
             {"who", who}, {"reason", reason}});
    if (persist_locked(error)) return true;
    records_ = records; events_ = events; revision_ = revision;
    return false;
}

bool gate::can_promote(const std::string & task_id, std::string & reason) const {
    return can_complete(task_id, reason);
}

size_t gate::open_task_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!storage_current_locked()) return std::max<size_t>(1, records_.size());
    size_t open = 0;
    for (const auto & item : records_) {
        if (task_open_locked(item.second)) ++open;
    }
    return open;
}

std::vector<std::string> gate::open_task_ids() const {
    std::lock_guard<std::mutex> lock(mutex_);
    storage_current_locked();
    std::vector<std::string> out;
    for (const auto & item : records_) {
        if (task_open_locked(item.second)) out.push_back(item.first);
    }
    return out;
}

std::vector<std::string> gate::open_task_ids_for_scope(const std::string & profile,
        const std::string & conversation, const std::string & branch) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!storage_current_locked()) return {"__definition_of_done_store_unavailable__"};
    std::vector<std::string> out;
    for (const auto & item : records_) {
        const auto & r = item.second;
        if (task_open_locked(r) && (r.profile_id.empty() ||
                (r.profile_id == profile && r.conversation_id == conversation && r.branch_id == branch)))
            out.push_back(item.first);
    }
    return out;
}

bool gate::get(const std::string & task_id, verdict_record & out) const {
    std::lock_guard<std::mutex> lock(mutex_);
    storage_current_locked();
    const auto it = records_.find(task_id);
    if (it == records_.end()) return false;
    out = it->second;
    return true;
}

size_t gate::size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return records_.size();
}

uint64_t gate::revision() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return revision_;
}

nlohmann::json gate::to_json() const {
    std::lock_guard<std::mutex> lock(mutex_);
    storage_current_locked();
    nlohmann::json tasks = nlohmann::json::array();
    size_t open = 0;
    for (const auto & item : records_) {
        const auto & r = item.second;
        const auto summary = summarize_locked(r);
        if (task_open_locked(r)) ++open;
        nlohmann::json criteria = nlohmann::json::array();
        for (const auto & c : r.criteria) {
            nlohmann::json row = {{"id", c.id}, {"text", clip(c.text, 240)}, {"required", c.required}};
            const auto v = r.criterion_verdicts.find(c.id);
            row["verdict"] = v == r.criterion_verdicts.end()
                    ? "pending" : criterion_state_name(v->second.state);
            if (v != r.criterion_verdicts.end()) {
                row["source"] = v->second.source;
                row["who"] = clip(v->second.who, 128);
                row["verdict_reason"] = clip(v->second.reason, 240);
                row["updated_ms"] = v->second.updated_ms;
            }
            criteria.push_back(std::move(row));
        }
        nlohmann::json evidence = nlohmann::json::array();
        for (const auto & e : r.evidence) {
            evidence.push_back({{"criterion_id", e.criterion_id}, {"kind", e.kind},
                    {"digest", e.digest}, {"detail", clip(e.detail, 240)}});
        }
        tasks.push_back({
            {"task_id", r.task_id},
            {"profile_id", r.profile_id}, {"conversation_id", r.conversation_id}, {"branch_id", r.branch_id},
            {"criteria", criteria},
            {"evidence", evidence},
            {"verdict", verdict_name(r.state)},
            {"progress", {{"required", summary.required}, {"satisfied", summary.satisfied},
                    {"verified", summary.verified}, {"failed", summary.failed},
                    {"waived", summary.waived}, {"pending", summary.pending},
                    {"unsatisfied", summary.unsatisfied}}},
            {"verifier", r.verifier},
            {"verifier_identity", r.verifier_identity},
            {"reason", r.reason},
            {"updated_ms", r.updated_ms},
        });
    }
    const bool healthy = storage_current_locked();
    return {{"tasks", std::move(tasks)}, {"count", records_.size()}, {"open", healthy ? open : std::max<size_t>(1, open)},
            {"storage", {{"enabled", !store_path_.empty()}, {"healthy", healthy}, {"error", store_error_}}}};
}

std::vector<nlohmann::json> gate::take_events() {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<nlohmann::json> out;
    out.swap(events_);
    return out;
}

} // namespace server_definition_of_done
