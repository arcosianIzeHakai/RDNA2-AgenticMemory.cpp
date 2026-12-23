// Included once, inside server_skills_runtime in server-skills-runtime.cpp.
namespace {
namespace skill_store = server_skill_storage;
using skill_json = nlohmann::json;

bool skill_name(const std::string & value) {
    if(!safe_component(value) || value.back()=='.')return false;
    auto stem=value.substr(0,value.find('.'));
    for(auto & c:stem)c=char(std::toupper(static_cast<unsigned char>(c)));
    if(stem=="CON" || stem=="PRN" || stem=="AUX" || stem=="NUL")return false;
    return !(stem.size()==4 && (stem.substr(0,3)=="COM" || stem.substr(0,3)=="LPT") && stem[3]>='1' && stem[3]<='9');
}

skill_json skill_parse(const std::string & raw) {
    std::vector<std::set<std::string>> objects;
    return skill_json::parse(raw, [&](int depth, skill_json::parse_event_t event, skill_json & value) {
        skill_store::require(depth <= 32, "skill control JSON nesting exceeds limit");
        if (event == skill_json::parse_event_t::object_start) objects.emplace_back();
        if (event == skill_json::parse_event_t::key)
            skill_store::require(!objects.empty() && objects.back().insert(value.get<std::string>()).second,
                    "duplicate key in skill control JSON");
        if (event == skill_json::parse_event_t::object_end) objects.pop_back();
        return true;
    });
}
skill_json skill_manifest(const SkillCapabilityManifest & value) {
    return {{"allow_network", value.allow_network}, {"allow_script_exec", value.allow_script_exec},
            {"allowed_paths", value.allowed_paths}, {"required_tools", value.required_tools}};
}
std::string skill_manifest_bytes(const SkillCapabilityManifest & value) { return skill_manifest(value).dump(2)+"\n"; }
skill_json skill_envelope(const skill_json & payload) {
    return {{"schema", 2}, {"payload", payload}, {"sha256", skill_store::sha256(payload.dump())}};
}
skill_json skill_unwrap(const std::string & raw) {
    auto document = skill_parse(raw);
    skill_store::require(document.is_object() && document.size() == 3 && document.at("schema") == 2 &&
            document.at("sha256") == skill_store::sha256(document.at("payload").dump()),
            "skill control envelope is corrupt or unbound; original data preserved");
    return document.at("payload");
}
bool skill_receipt_valid(const proposal & value) {
    const auto & r = value.test_receipt;
    if (!value.automatic) {
        if(r.is_object() && r.empty())return true;
        // Migration provenance is explicitly not a test/pass attestation.
        return r.is_object() && r.size()==3 && r.value("kind",std::string())=="legacy_migration" &&
                skill_store::is_sha256(r.at("legacy_index_sha256").get<std::string>()) &&
                (r.at("legacy_state")=="staged" || r.at("legacy_state")=="approved" || r.at("legacy_state")=="rejected");
    }
    return r.is_object() && r.size() == 5 && r.value("passed", false) &&
            r.at("version") == value.version && r.at("content_sha256") == value.content_sha256 &&
            skill_store::is_sha256(r.at("test_sha256").get<std::string>()) &&
            skill_store::is_sha256(r.at("evidence_sha256").get<std::string>());
}
bool skill_legacy_pending(const proposal & value) {
    return !value.automatic && value.test_receipt.value("kind",std::string())=="legacy_migration" &&
            value.test_receipt.at("legacy_state")=="staged" && value.state=="staged";
}
bool skill_legacy_history(const proposal & value) {
    return !value.automatic && value.test_receipt.value("kind",std::string())=="legacy_migration" &&
            value.test_receipt.at("legacy_state")==value.state && value.state!="staged";
}
void skill_verify_stage(const fs::path & directory, proposal & value) {
    skill_store::require(fs::is_directory(fs::symlink_status(directory)),"staged proposal directory is redirected or absent");
    value.instructions = skill_store::read(directory / "SKILL.md", 64*1024);
    const auto manifest = skill_store::read(directory / "manifest.json", 64*1024);
    skill_store::require(manifest == skill_manifest_bytes(value.manifest) &&
            authoring_queue::content_hash(value.name, value.summary, value.instructions, value.manifest, value.version)
                == value.content_sha256 && skill_receipt_valid(value),
            "staged skill bytes or bound validation receipt changed; original data preserved");
}
proposal skill_proposal(const skill_json & item) {
    proposal p;
    p.id = item.at("id").get<std::string>(); p.name = item.at("name").get<std::string>();
    p.summary = item.at("summary").get<std::string>(); p.state = item.at("state").get<std::string>();
    p.reviewer = item.at("reviewer").get<std::string>(); p.note = item.at("note").get<std::string>();
    p.created_at_ms = item.at("created_at_ms").get<int64_t>();
    p.reviewed_at_ms = item.at("reviewed_at_ms").get<int64_t>();
    p.version = item.at("version").get<uint64_t>(); p.automatic = item.at("automatic").get<bool>();
    p.content_sha256 = item.at("content_sha256").get<std::string>();
    p.reviewed_sha256 = item.at("reviewed_sha256").get<std::string>();
    p.test_receipt = item.at("test_receipt");
    p.manifest.allow_network = item.at("allow_network").get<bool>();
    p.manifest.allow_script_exec = item.at("allow_script_exec").get<bool>();
    p.manifest.allowed_paths = item.at("allowed_paths").get<std::vector<std::string>>();
    p.manifest.required_tools = item.at("required_tools").get<std::vector<std::string>>();
    skill_store::require(p.id.rfind("prop-", 0) == 0 && safe_component(p.id) && skill_name(p.name) &&
            p.summary.size() > 0 && p.summary.size() <= 400 && p.version > 0 &&
            skill_store::is_sha256(p.content_sha256) && p.reviewer.size() <= 128 && p.note.size() <= 1024 &&
            (p.state == "staged" || p.state == "approved" || p.state == "rejected") &&
            (p.state == "staged" ? p.reviewed_sha256.empty() && p.reviewer.empty() && p.note.empty() :
                (skill_legacy_history(p) ? p.reviewed_sha256.empty() : p.reviewed_sha256 == p.content_sha256) &&
                    !p.reviewer.empty() && !p.note.empty()),
            "invalid or unbound skill proposal index entry");
    skill_store::require(skill_manifest_bytes(p.manifest).size() <= 64*1024 && skill_receipt_valid(p),
            "invalid skill manifest or validation receipt");
    return p;
}
skill_json skill_migrate_legacy(const skill_json & legacy,const fs::path & root,const fs::path & skills,
        const std::string & raw_hash) {
    const std::set<std::string> fields{"id","name","summary","instructions_bytes","allow_network","allow_script_exec",
            "allowed_paths","required_tools","state","reviewer","note","created_at_ms","reviewed_at_ms"};
    skill_store::require(legacy.is_object() && legacy.size()==2 && legacy.contains("seq") &&
            legacy.contains("proposals") && legacy.at("seq").is_number_unsigned() &&
            legacy.at("proposals").is_array() && legacy.at("proposals").size()<=128,
            "legacy proposal index has an unknown or malformed schema; original preserved");
    // New-style intents beside a legacy index cannot be attributed safely.
    for(const auto & file:fs::directory_iterator(root)) {
        const auto name=file.path().filename().u8string();
        skill_store::require(name.rfind("approval-",0)!=0,"legacy index has ambiguous approval intents; preserved");
    }
    auto rows=skill_json::array();std::set<std::string> seen;
    for(const auto & old:legacy.at("proposals")) {
        std::set<std::string> actual;
        skill_store::require(old.is_object(),"legacy proposal is not an object");
        for(auto it=old.begin();it!=old.end();++it)actual.insert(it.key());
        skill_store::require(actual==fields,"legacy proposal has missing or unknown recorded fields");
        auto row=old;row["version"]=1;row["automatic"]=false;
        row["content_sha256"]=std::string(64,'0');row["reviewed_sha256"]="";
        row["test_receipt"]={{"kind","legacy_migration"},{"legacy_index_sha256",raw_hash},{"legacy_state",old.at("state")}};
        auto p=skill_proposal(row);const auto sequence=std::stoull(p.id.substr(5));
        skill_store::require(sequence>0 && sequence<=legacy.at("seq").get<uint64_t>() &&
                p.id=="prop-"+std::to_string(sequence) && seen.insert(p.id).second,
                "legacy proposal IDs are duplicated or ambiguous");
        skill_store::require(p.created_at_ms>0 && (p.state=="staged" ? p.reviewed_at_ms==0 : p.reviewed_at_ms>0),
                "legacy review timestamps are missing or inconsistent");
        const auto directory=root/p.id;
        skill_store::require(fs::is_directory(fs::symlink_status(directory)),"legacy staged directory missing or redirected");
        std::set<std::string> staged_files;
        for(const auto & file:fs::directory_iterator(directory))staged_files.insert(file.path().filename().u8string());
        skill_store::require(staged_files==std::set<std::string>{"SKILL.md","manifest.json"},
                "legacy staged directory contains missing or unrecorded files");
        p.instructions=skill_store::read(directory/"SKILL.md",64*1024);
        skill_store::require(!p.instructions.empty() && old.at("instructions_bytes")==p.instructions.size() &&
                skill_store::read(directory/"manifest.json",64*1024)==skill_manifest_bytes(p.manifest),
                "legacy staged length/manifest does not match recorded fields; original preserved");
        skill_store::require(p.state!="staged" || !fs::exists(skills/p.name),
                "legacy pending proposal has an ambiguous live target; original preserved");
        p.content_sha256=authoring_queue::content_hash(p.name,p.summary,p.instructions,p.manifest,p.version);
        rows.push_back(p.to_json());
    }
    return {{"seq",legacy.at("seq")},{"proposals",rows}};
}
bool skill_directory_matches(const fs::path & directory, const proposal & p) {
    if (!fs::is_directory(fs::symlink_status(directory))) return false;
    const std::set<std::string> expected{"SKILL.md", "manifest.json", "proposal-review.json"};
    std::set<std::string> actual;
    for (const auto & file : fs::directory_iterator(directory)) actual.insert(file.path().filename().u8string());
    return actual == expected && skill_store::read(directory / "SKILL.md", 64*1024) == p.instructions &&
            skill_store::read(directory / "manifest.json", 64*1024) == skill_manifest_bytes(p.manifest) &&
            skill_store::read(directory / "proposal-review.json", 128*1024) == skill_envelope(p.to_json()).dump(2)+"\n";
}
} // namespace

nlohmann::json proposal::to_json() const {
    skill_json result{{"id", id}, {"name", name}, {"summary", summary}, {"instructions_bytes", instructions.size()},
            {"allow_network", manifest.allow_network}, {"allow_script_exec", manifest.allow_script_exec},
            {"allowed_paths", manifest.allowed_paths}, {"required_tools", manifest.required_tools},
            {"state", state}, {"reviewer", reviewer}, {"note", note}, {"created_at_ms", created_at_ms},
            {"reviewed_at_ms", reviewed_at_ms}, {"version", version}, {"automatic", automatic},
            {"content_sha256", content_sha256}, {"reviewed_sha256", reviewed_sha256}, {"test_receipt", test_receipt}};
    if(test_receipt.value("kind",std::string())=="legacy_migration") {
        result["legacy_current_review_required"]=skill_legacy_pending(*this);
        result["historical_review_unverified"]=skill_legacy_history(*this);
        result["identity_basis"]="current_staged_bytes_after_legacy_migration";
    }
    return result;
}

std::string authoring_queue::content_hash(const std::string & name, const std::string & summary,
        const std::string & instructions, const SkillCapabilityManifest & manifest, uint64_t version) {
    return skill_store::sha256(skill_json{{"schema", 1}, {"name", name}, {"summary", summary},
            {"version", version}, {"skill_sha256", skill_store::sha256(instructions)},
            {"manifest_sha256", skill_store::sha256(skill_manifest_bytes(manifest))}}.dump());
}

authoring_queue::authoring_queue(std::string staging_root, std::string skills_root)
    : staging_root_(std::move(staging_root)), skills_root_(std::move(skills_root)) {
    try {
        const auto staging = fs::weakly_canonical(fs::absolute(fs::u8path(staging_root_)));
        const auto skills = fs::weakly_canonical(fs::absolute(fs::u8path(skills_root_)));
        auto inside = [](const fs::path & a, const fs::path & b) {
            auto x=a.begin(), y=b.begin(); for (;x!=a.end() && y!=b.end() && *x==*y;++x,++y) {}
            return y==b.end();
        };
        skill_store::require(!inside(staging, skills) && !inside(skills, staging),
                "staging and live skill catalog must be separate directories");
        staging_root_=staging.u8string(); skills_root_=skills.u8string();
        skill_store::writer_lock writer(staging);
        if (!load_locked(&load_error_) || !recover_locked(&load_error_)) return;
    } catch (const std::exception & e) { load_error_=e.what(); }
}

bool authoring_queue::load_locked(std::string * error) {
    try {
        const auto root=fs::u8path(staging_root_); const auto index=root/"proposals.json";
        if (!fs::exists(index)) {
            for (const auto & file:fs::directory_iterator(root)) {
                const auto name=file.path().filename().u8string();
                // The immutable workspace routing binding is metadata written
                // by the authoring workspace before the first proposal. It is
                // not proposal data, so it must not block a clean initialize;
                // anything else beside a missing index is unrecoverable data.
                skill_store::require(name==".skill-writer.lock" || name=="workspace-routing.json",
                        "proposal index missing beside existing data; recovery required");
            }
            proposals_.clear(); order_.clear(); seq_=0; return true;
        }
        const auto raw=skill_store::read(index,4*1024*1024);
        const auto parsed_document=skill_parse(raw);
        skill_json doc;
        if(parsed_document.is_object() && !parsed_document.contains("schema")) {
            const auto raw_hash=skill_store::sha256(raw);
            doc=skill_migrate_legacy(parsed_document,root,fs::u8path(skills_root_),raw_hash);
            const auto backup=root/("proposals.legacy-"+raw_hash+".json");
            if(fs::exists(backup))skill_store::require(skill_store::read(backup,4*1024*1024)==raw,
                    "legacy backup conflicts with original index; all files preserved");
            else skill_store::write_new(backup,raw);
            if(failure_injector_)failure_injector_("after_legacy_backup");
            skill_store::write_atomic(index,skill_envelope(doc).dump(2)+"\n");
        } else doc=skill_unwrap(raw);
        const auto sequence=doc.at("seq").get<uint64_t>();
        const auto & rows=doc.at("proposals");
        skill_store::require(rows.is_array() && rows.size()<=128,"proposal index exceeds bound");
        std::map<std::string,proposal> parsed; std::vector<std::string> order;
        for (const auto & row:rows) {
            auto p=skill_proposal(row);
            const auto numeric=std::stoull(p.id.substr(5));
            skill_store::require(numeric>0 && numeric<=sequence && p.id=="prop-"+std::to_string(numeric) &&
                    !parsed.count(p.id),"duplicate or invalid proposal sequence");
            skill_verify_stage(root/p.id,p);
            skill_store::require(row.at("instructions_bytes")==p.instructions.size(),"proposal length changed");
            order.push_back(p.id); parsed.emplace(p.id,std::move(p));
        }
        proposals_.swap(parsed); order_.swap(order); seq_=sequence; return true;
    } catch (const std::exception & e) { if(error)*error=e.what(); return false; }
}

void authoring_queue::set_max_proposals(size_t value) {
    std::lock_guard<std::mutex> lock(mu_); max_proposals_=std::clamp<size_t>(value,1,128);
}
void authoring_queue::set_failure_injector_for_tests(std::function<void(const std::string &)> fn) {
    std::lock_guard<std::mutex> lock(mu_); failure_injector_=std::move(fn);
}
void authoring_queue::set_validation_verifier(validation_verifier fn) {
    std::lock_guard<std::mutex> lock(mu_);validation_verifier_=std::move(fn);
}
bool authoring_queue::save_locked(std::string * error) const {
    try {
        auto rows=skill_json::array(); for(const auto & id:order_) rows.push_back(proposals_.at(id).to_json());
        skill_store::write_atomic(fs::u8path(staging_root_)/"proposals.json",
                skill_envelope({{"seq",seq_},{"proposals",rows}}).dump(2)+"\n");
        return true;
    } catch(const std::exception & e) {if(error)*error=e.what();return false;}
}

bool authoring_queue::publish_locked(const proposal & p, std::string * error) const {
    try {
        const auto skills=fs::u8path(skills_root_); const auto target=skills/p.name;
        fs::create_directories(skills);
        if(fs::exists(target)) {
            skill_store::require(skill_directory_matches(target,p),"live skill already exists with different content; preserved");
            return true;
        }
        // Sibling of the catalog, never a discoverable directory inside it.
        const auto temporary=skills.parent_path()/(".skill-publish-"+
                skill_store::sha256(staging_root_+"\n"+p.id+"\n"+p.content_sha256));
        if (!fs::exists(temporary)) fs::create_directory(temporary);
        skill_store::require(fs::is_directory(fs::symlink_status(temporary)),"publication preparation directory is redirected");
        const auto receipt=skill_envelope(p.to_json()).dump(2)+"\n";
        const std::vector<std::pair<std::string,std::string>> files{
            {"proposal-review.json",receipt},{"manifest.json",skill_manifest_bytes(p.manifest)},{"SKILL.md",p.instructions}};
        for(const auto & file:files) {
            if(fs::exists(temporary/file.first)) {
                skill_store::require(skill_store::read(temporary/file.first,128*1024)==file.second,
                        "interrupted publication bytes changed; preserved for recovery");
            } else skill_store::write_new(temporary/file.first,file.second);
        }
        skill_store::require(skill_directory_matches(temporary,p),"publication preparation is incomplete");
        skill_store::rename_new(temporary,target); return true;
    } catch(const std::exception & e) {if(error)*error=e.what();return false;}
}

bool authoring_queue::recover_locked(std::string * error) {
    try {
        bool changed=false;
        for(const auto & id:order_) {
            auto & p=proposals_.at(id); const auto intent=fs::u8path(staging_root_)/("approval-"+id+".json");
            if(p.state=="staged" && fs::exists(intent)) {
                auto approved=skill_proposal(skill_unwrap(skill_store::read(intent,128*1024)));
                approved.instructions=p.instructions;
                auto original=approved; original.state=p.state; original.reviewer.clear(); original.note.clear();
                original.reviewed_sha256.clear(); original.reviewed_at_ms=0;
                skill_store::require(approved.state=="approved" && original.to_json()==p.to_json(),
                        "approval intent does not match immutable proposal");
                if(!publish_locked(approved,error))return false;
                p=std::move(approved); changed=true;
            } else if(p.state=="approved" && !skill_legacy_history(p) && !publish_locked(p,error))return false;
        }
        return !changed || save_locked(error);
    } catch(const std::exception & e) {if(error)*error=e.what();return false;}
}

bool authoring_queue::propose(const std::string & name,const std::string & summary,const std::string & instructions,
        const SkillCapabilityManifest & manifest,std::string * id,std::string * error) {
    return propose_impl(name,summary,instructions,manifest,1,false,skill_json::object(),id,error);
}
bool authoring_queue::propose_automatic(const std::string & name,const std::string & summary,const std::string & instructions,
        const SkillCapabilityManifest & manifest,uint64_t version,const skill_json & receipt,std::string * id,std::string * error) {
    return propose_impl(name,summary,instructions,manifest,version,true,receipt,id,error);
}
bool authoring_queue::propose_impl(const std::string & name,const std::string & summary,const std::string & instructions,
        const SkillCapabilityManifest & manifest,uint64_t version,bool automatic,const skill_json & receipt,
        std::string * id,std::string * error) {
    std::lock_guard<std::mutex> lock(mu_);
    try {
        skill_store::require(load_error_.empty(),load_error_.c_str());
        skill_store::require(skill_name(name) && !summary.empty() && summary.size()<=400 &&
                !instructions.empty() && instructions.size()<=64*1024 && version>0 &&
                skill_manifest_bytes(manifest).size()<=64*1024,"invalid or oversized skill proposal");
        skill_store::writer_lock writer(fs::u8path(staging_root_));
        if(!load_locked(&load_error_)||!recover_locked(&load_error_)) {if(error)*error=load_error_;return false;}
        skill_store::require(proposals_.size()<max_proposals_,"the proposal queue is full");
        for(const auto & row:proposals_)skill_store::require(row.second.name!=name || row.second.state!="staged",
                "a staged proposal for that skill already exists");
        if(!fs::exists(fs::u8path(staging_root_)/"proposals.json") && !save_locked(error))return false;
        uint64_t next=seq_; size_t attempts=0;
        do {
            skill_store::require(next<UINT64_MAX && attempts++<1024,"proposal sequence exhausted; recovery required"); ++next;
        } while(fs::exists(fs::u8path(staging_root_)/("prop-"+std::to_string(next))));
        proposal p; p.id="prop-"+std::to_string(next); p.name=name; p.summary=summary; p.instructions=instructions;
        p.manifest=manifest; p.version=version; p.automatic=automatic; p.test_receipt=receipt;
        p.content_sha256=content_hash(name,summary,instructions,manifest,version); p.state="staged";p.created_at_ms=now_ms();
        skill_store::require(skill_receipt_valid(p),"automatic proposal requires passing version/content/test/evidence receipts");
        if(automatic) {
            std::string refusal;
            if(!(validation_verifier_ && validation_verifier_(p,refusal))) {
                if(error)*error = refusal.empty() ? "automatic proposal test/evidence receipt is not verified by the host" : refusal;
                return false;
            }
        }
        const auto directory=fs::u8path(staging_root_)/p.id;
        skill_store::require(fs::create_directory(directory),"proposal staging directory already exists");
        skill_store::write_new(directory/"SKILL.md",instructions);
        skill_store::write_new(directory/"manifest.json",skill_manifest_bytes(manifest));
        const auto old_seq=seq_; seq_=next; order_.push_back(p.id); proposals_.emplace(p.id,p);
        if(!save_locked(error)) {proposals_.erase(p.id);order_.pop_back();seq_=old_seq;return false;}
        if(id)*id=p.id;return true;
    } catch(const std::exception & e) {if(error)*error=e.what();return false;}
}

bool authoring_queue::review(const std::string & id,bool approve,const std::string & reviewer,
        const std::string & note,std::string * error) {
    return review(id,approve,reviewer,note,std::string(),error);
}
bool authoring_queue::review(const std::string & id,bool approve,const std::string & reviewer,
        const std::string & note,const std::string & expected,std::string * error) {
    std::lock_guard<std::mutex> lock(mu_);
    bool intent_written=false;
    try {
        skill_store::require(load_error_.empty(),load_error_.c_str());
        skill_store::require(!reviewer.empty() && reviewer.size()<=128 && !note.empty() && note.size()<=1024,
                "a bounded reviewer and review note are required");
        skill_store::writer_lock writer(fs::u8path(staging_root_));
        if(!load_locked(&load_error_)||!recover_locked(&load_error_)) {if(error)*error=load_error_;return false;}
        const auto found=proposals_.find(id);
        skill_store::require(found!=proposals_.end(),"unknown proposal");
        const auto original=found->second;
        skill_store::require(original.state=="staged","the proposal was already reviewed");
        skill_store::require(!skill_legacy_pending(original) || expected==original.content_sha256,
                "migrated proposal requires explicit current-content hash review");
        skill_store::require(expected.empty() || expected==original.content_sha256,"review hash does not match proposal");
        proposal reviewed=original; skill_verify_stage(fs::u8path(staging_root_)/id,reviewed);
        if(approve && reviewed.automatic) {
            std::string refusal;
            if(!(validation_verifier_ && validation_verifier_(reviewed,refusal))) {
                if(error)*error = refusal.empty() ? "automatic proposal test/evidence receipt is not verified by the host" : refusal;
                return false;
            }
        }
        reviewed.state=approve?"approved":"rejected";reviewed.reviewer=reviewer;reviewed.note=note;
        reviewed.reviewed_at_ms=now_ms();reviewed.reviewed_sha256=reviewed.content_sha256;
        if(approve) {
            skill_store::require(!fs::exists(fs::u8path(skills_root_)/reviewed.name),
                    "a skill with that name already exists; original target preserved");
            skill_store::write_new(fs::u8path(staging_root_)/("approval-"+id+".json"),
                    skill_envelope(reviewed.to_json()).dump(2)+"\n");
            intent_written=true;
            if(failure_injector_)failure_injector_("after_intent");
            if(!publish_locked(reviewed,error)) {load_error_="durable approval needs recovery: "+(error?*error:std::string());return false;}
            if(failure_injector_)failure_injector_("after_publish");
        }
        found->second=reviewed;
        if(!save_locked(error)) {found->second=original;if(intent_written)load_error_="durable approval needs index recovery";return false;}
        return true;
    } catch(const std::exception & e) {
        if(intent_written)load_error_="durable approval needs recovery";
        if(error)*error=e.what();return false;
    }
}

nlohmann::json authoring_queue::list() const {
    std::lock_guard<std::mutex> lock(mu_);auto rows=skill_json::array();
    for(const auto & id:order_)rows.push_back(proposals_.at(id).to_json());
    skill_json result{{"staging_root",staging_root_},{"skills_root",skills_root_},
            {"count",rows.size()},{"proposals",rows},{"read_only",!load_error_.empty()}};
    if(!load_error_.empty())result["error"]=load_error_;
    return result;
}
