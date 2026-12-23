#include "server-skills-runtime.h"
#include "server-skill-storage.h"
#include "server-skill-authoring-trajectory.h"
#include <chrono>
#include <fstream>
#include <iostream>

namespace fs=std::filesystem;
using namespace server_skills_runtime;
using json=nlohmann::json;
namespace store=server_skill_storage;
static size_t checks=0;
#define CHECK(test) do {++checks;if(!(test))throw std::runtime_error(std::to_string(__LINE__)+": " #test);}while(false)
static const std::string instructions="---\nname: example\ndescription: bounded fixture\n---\n# fixture\n";
static server_workspace_index::SkillCapabilityManifest manifest;
static std::string propose(authoring_queue & queue,const std::string & name="example") {
    std::string id,error;CHECK(queue.propose(name,"bounded fixture",instructions,manifest,&id,&error));return id;
}
static void corrupt(const fs::path & path,const std::string & bytes) {
    std::ofstream output(path,std::ios::binary|std::ios::trunc);output<<bytes;output.close();CHECK(bool(output));
}
static json first(const authoring_queue & queue) {return queue.list().at("proposals").at(0);}

static void manual(const fs::path & root) {
    const auto staging=root/"staging", skills=root/"skills";
    authoring_queue queue(staging.u8string(),skills.u8string());auto id=propose(queue);
    const auto hash=first(queue).at("content_sha256").get<std::string>();
    std::string error;
    CHECK(!queue.review(id,true,"owner","reviewed",std::string(64,'0'),&error));
    CHECK(!fs::exists(skills/"example"));
    CHECK(queue.review(id,true,"owner","reviewed unchanged original bytes",&error));
    CHECK(store::read(skills/"example"/"SKILL.md",65536)==instructions);
    CHECK(fs::exists(skills/"example"/"proposal-review.json"));
    authoring_queue restart(staging.u8string(),skills.u8string());
    CHECK(!restart.list().at("read_only").get<bool>());
    CHECK(first(restart).at("state")=="approved" && first(restart).at("reviewed_sha256")==hash);
    CHECK(!restart.review(id,true,"owner","duplicate review",&error));
    // A stale second instance refreshes committed state under the native lock.
    authoring_queue peer(staging.u8string(),skills.u8string());
    const auto second=propose(restart,"second"); const auto third=propose(peer,"third");
    CHECK(second=="prop-2" && third=="prop-3");
    CHECK(peer.review(third,false,"owner","reject fixture",&error));
    CHECK(!fs::exists(skills/"third"));
}
static void crash_window(const fs::path & root,const std::string & phase,bool damage_target=false) {
    const auto staging=root/"staging", skills=root/"skills";
    authoring_queue queue(staging.u8string(),skills.u8string());auto id=propose(queue);
    queue.set_failure_injector_for_tests([&](const std::string & at) {if(at==phase)throw std::runtime_error("injected interruption");});
    std::string error;
    CHECK(!queue.review(id,true,"owner","durable approved intent",&error));
    CHECK(queue.list().at("read_only").get<bool>());
    CHECK(fs::exists(staging/("approval-"+id+".json")));
    CHECK(fs::exists(skills/"example")== (phase=="after_publish"));
    if(damage_target)corrupt(skills/"example"/"SKILL.md","owner data must survive");
    const auto old_index=store::read(staging/"proposals.json",4*1024*1024);
    authoring_queue restart(staging.u8string(),skills.u8string());
    if(damage_target) {
        CHECK(restart.list().at("read_only").get<bool>());
        CHECK(store::read(skills/"example"/"SKILL.md",65536)=="owner data must survive");
        CHECK(store::read(staging/"proposals.json",4*1024*1024)==old_index);
    } else {
        CHECK(!restart.list().at("read_only").get<bool>());
        CHECK(first(restart).at("state")=="approved");
        CHECK(store::read(skills/"example"/"SKILL.md",65536)==instructions);
        authoring_queue twice(staging.u8string(),skills.u8string());
        CHECK(first(twice).at("state")=="approved");
    }
}
static void damaged_stage(const fs::path & root,bool damage_manifest) {
    const auto staging=root/"staging",skills=root/"skills";
    authoring_queue queue(staging.u8string(),skills.u8string());auto id=propose(queue);
    const auto saved=store::read(staging/"proposals.json",4*1024*1024);
    const auto file=staging/id/(damage_manifest?"manifest.json":"SKILL.md");
    corrupt(file,"changed staged bytes");std::string error;
    CHECK(!queue.review(id,true,"owner","approval must be refused",&error));
    CHECK(queue.list().at("read_only").get<bool>());
    CHECK(store::read(staging/"proposals.json",4*1024*1024)==saved);
    CHECK(store::read(file,65536)=="changed staged bytes");CHECK(!fs::exists(skills/"example"));
}
static void damaged_index(const fs::path & root,bool valid_json) {
    const auto staging=root/"staging",skills=root/"skills";
    authoring_queue queue(staging.u8string(),skills.u8string());auto id=propose(queue);
    const auto index=staging/"proposals.json";
    auto bytes=store::read(index,4*1024*1024);
    if(valid_json) {auto value=json::parse(bytes);value["payload"]["seq"]=999;bytes=value.dump();}
    else bytes="{truncated-index";
    corrupt(index,bytes);authoring_queue restart(staging.u8string(),skills.u8string());
    CHECK(restart.list().at("read_only").get<bool>());
    std::string error,another;
    CHECK(!restart.propose("other","summary","body",manifest,&another,&error));
    CHECK(!restart.review(id,true,"owner","refuse corrupt index",&error));
    CHECK(store::read(index,4*1024*1024)==bytes);
    CHECK(store::read(staging/id/"SKILL.md",65536)==instructions);
}
static void automatic(const fs::path & root) {
    const auto staging=root/"staging",skills=root/"skills";
    authoring_queue queue(staging.u8string(),skills.u8string());
    json receipt{{"passed",true},{"version",7},
        {"content_sha256",authoring_queue::content_hash("example","bounded fixture",instructions,manifest,7)},
        {"test_sha256",store::sha256("measured deterministic test")},{"evidence_sha256",store::sha256("exact evidence bytes")}};
    std::string id,error;
    CHECK(!queue.propose_automatic("example","bounded fixture",instructions,manifest,7,receipt,&id,&error));
    queue.set_validation_verifier([&](const proposal & p,std::string &) {return p.test_receipt==receipt;});
    auto failed=receipt;failed["passed"]=false;
    CHECK(!queue.propose_automatic("example","bounded fixture",instructions,manifest,7,failed,&id,&error));
    failed=receipt;failed["content_sha256"]=std::string(64,'0');
    CHECK(!queue.propose_automatic("example","bounded fixture",instructions,manifest,7,failed,&id,&error));
    CHECK(queue.propose_automatic("example","bounded fixture",instructions,manifest,7,receipt,&id,&error));
    authoring_queue restart(staging.u8string(),skills.u8string());
    CHECK(!restart.review(id,true,"owner","missing trusted validator",&error));
    restart.set_validation_verifier([&](const proposal & p,std::string &) {return p.test_receipt==receipt;});
    CHECK(restart.review(id,true,"owner","reviewed measured proposal",receipt.at("content_sha256").get<std::string>(),&error));
    CHECK(first(restart).at("version")==7 && first(restart).at("test_receipt")==receipt);
}
static void automatic_trajectory(const fs::path & root) {
    const auto staging=root/"staging",skills=root/"skills";
    authoring_queue queue(staging.u8string(),skills.u8string());
    auto receipt_for=[&](const std::string & name,const std::string & source) {
        return json{{"passed",true},{"version",7},
            {"content_sha256",authoring_queue::content_hash(name,"bounded fixture",source,manifest,7)},
            {"test_sha256",store::sha256("measured deterministic test")},
            {"evidence_sha256",store::sha256("exact evidence bytes")}};
    };
    auto trajectory_verifier=[&](const proposal & p,std::string & why) {
        server_skill_authoring_trajectory::proposal authored;
        authored.name=p.name;authored.summary=p.summary;authored.source=p.instructions;
        authored.capabilities.allow_network=p.manifest.allow_network;
        authored.capabilities.allow_script_exec=p.manifest.allow_script_exec;
        authored.capabilities.allowed_paths=p.manifest.allowed_paths;
        authored.capabilities.required_tools=p.manifest.required_tools;
        const auto verdict=server_skill_authoring_trajectory::verify_skill(authored);
        if(verdict.accepted)return true;
        why="trajectory verifier:";
        for(const auto & reason:verdict.reasons)why+=" "+reason;
        return false;
    };
    queue.set_validation_verifier(trajectory_verifier);
    std::string id,error;
    // An accepted trajectory queues the skill.
    CHECK(queue.propose_automatic("example","bounded fixture",instructions,manifest,7,receipt_for("example",instructions),&id,&error));
    // A rejected one does not, and the queue keeps its state.
    const auto before=queue.list().at("proposals");
    const std::string dangerous="---\nname: danger\ndescription: bounded fixture\n---\nrm -rf /\n";
    CHECK(!queue.propose_automatic("danger","bounded fixture",dangerous,manifest,7,receipt_for("danger",dangerous),&id,&error));
    // The stable verifier reason is recorded in the error.
    CHECK(error.find("safety:")!=std::string::npos);
    CHECK(error.find("dangerous pattern")!=std::string::npos);
    CHECK(queue.list().at("proposals")==before);
    CHECK(!fs::exists(staging/"prop-2"));
    // The verifier can be unset and replaced as before.
    const std::string third="---\nname: third\ndescription: bounded fixture\n---\n";
    queue.set_validation_verifier({});
    CHECK(!queue.propose_automatic("third","bounded fixture",third,manifest,7,receipt_for("third",third),&id,&error));
    queue.set_validation_verifier(trajectory_verifier);
    CHECK(queue.propose_automatic("third","bounded fixture",third,manifest,7,receipt_for("third",third),&id,&error));
}
static void lock_and_conflict(const fs::path & root) {
    const auto staging=root/"staging",skills=root/"skills";
    authoring_queue queue(staging.u8string(),skills.u8string());const auto id=propose(queue);
    std::string another,error;
    CHECK(!queue.propose("CON","summary","body",manifest,&another,&error));
    {store::writer_lock writer(staging);CHECK(!queue.propose("other","summary","body",manifest,&another,&error));}
    fs::create_directories(skills/"example");corrupt(skills/"example"/"SKILL.md","existing owner skill");
    CHECK(!queue.review(id,true,"owner","must preserve existing target",&error));
    CHECK(!queue.list().at("read_only").get<bool>());
    CHECK(!fs::exists(staging/("approval-"+id+".json")));
    CHECK(store::read(skills/"example"/"SKILL.md",65536)=="existing owner skill");
}
static json legacy_row(const std::string & id,const std::string & name,const std::string & state) {
    return {{"id",id},{"name",name},{"summary","bounded fixture"},{"instructions_bytes",instructions.size()},
        {"allow_network",manifest.allow_network},{"allow_script_exec",manifest.allow_script_exec},
        {"allowed_paths",manifest.allowed_paths},{"required_tools",manifest.required_tools},
        {"state",state},{"reviewer",state=="staged"?"":"historical owner"},
        {"note",state=="staged"?"":"historical review"},{"created_at_ms",100},{"reviewed_at_ms",state=="staged"?0:200}};
}
static std::string write_legacy(const fs::path & root,json rows) {
    const auto staging=root/"staging";fs::create_directories(staging);
    for(const auto & row:rows) {
        const auto directory=staging/row.at("id").get<std::string>();fs::create_directories(directory);
        corrupt(directory/"SKILL.md",instructions);
        corrupt(directory/"manifest.json",json{{"allow_network",manifest.allow_network},
            {"allow_script_exec",manifest.allow_script_exec},{"allowed_paths",manifest.allowed_paths},
            {"required_tools",manifest.required_tools}}.dump(2)+"\n");
    }
    const auto raw=json{{"seq",rows.size()},{"proposals",rows}}.dump(2)+"\n";
    corrupt(staging/"proposals.json",raw);return raw;
}
static void legacy_migration(const fs::path & root) {
    const auto staging=root/"staging",skills=root/"skills";
    auto raw=write_legacy(root,json::array({legacy_row("prop-1","pending","staged"),
        legacy_row("prop-2","approved","approved"),legacy_row("prop-3","rejected","rejected"),
        legacy_row("prop-4","missing-approved","approved")}));
    std::string crlf;for(char c:raw){if(c=='\n')crlf+='\r';crlf+=c;}raw=std::move(crlf);
    corrupt(staging/"proposals.json",raw);
    fs::create_directories(skills/"approved");corrupt(skills/"approved"/"SKILL.md","existing historical approved bytes");
    corrupt(skills/"approved"/"extra.txt","unrecorded live owner file");
    fs::create_directories(skills/"rejected");corrupt(skills/"rejected"/"SKILL.md","unrelated owner skill");
    authoring_queue migrated(staging.u8string(),skills.u8string());
    CHECK(!migrated.list().at("read_only").get<bool>());
    const auto rows=migrated.list().at("proposals");
    CHECK(rows.at(0).at("legacy_current_review_required")==true);
    CHECK(rows.at(0).at("reviewed_sha256")=="");
    CHECK(rows.at(1).at("state")=="approved" && rows.at(1).at("historical_review_unverified")==true);
    CHECK(rows.at(2).at("state")=="rejected" && rows.at(2).at("historical_review_unverified")==true);
    CHECK(rows.at(1).at("reviewed_sha256")=="" && !rows.at(1).at("test_receipt").contains("passed"));
    const auto backup=staging/("proposals.legacy-"+store::sha256(raw)+".json");
    CHECK(store::read(backup,4*1024*1024)==raw);
    CHECK(store::read(skills/"approved"/"SKILL.md",65536)=="existing historical approved bytes");
    CHECK(store::read(skills/"approved"/"extra.txt",65536)=="unrecorded live owner file");
    CHECK(store::read(skills/"rejected"/"SKILL.md",65536)=="unrelated owner skill");
    CHECK(!fs::exists(skills/"pending"));std::string error;
    CHECK(!fs::exists(skills/"missing-approved"));
    CHECK(!migrated.review("prop-1",true,"owner","must explicitly review current hash",&error));
    CHECK(!migrated.review("prop-1",true,"owner","wrong current hash",std::string(64,'0'),&error));
    CHECK(migrated.review("prop-1",true,"owner","reviewed current staged bytes",
        rows.at(0).at("content_sha256").get<std::string>(),&error));
    CHECK(propose(migrated,"new-entry")=="prop-5");
    authoring_queue reopened(staging.u8string(),skills.u8string());
    CHECK(!reopened.list().at("read_only").get<bool>() && reopened.list().at("count")==5);
    CHECK(reopened.list().at("proposals").at(0).at("historical_review_unverified")==false);
    CHECK(store::read(backup,4*1024*1024)==raw);
    CHECK(store::read(skills/"approved"/"SKILL.md",65536)=="existing historical approved bytes");
    CHECK(!fs::exists(skills/"missing-approved"));
}
static void legacy_refusal(const fs::path & root,int kind) {
    const auto staging=root/"staging",skills=root/"skills";
    auto row=legacy_row("prop-1","pending","staged");
    if(kind==0)row["instructions_bytes"]=0;
    if(kind==1)row.erase("required_tools");
    const auto raw=write_legacy(root,kind==4?json::array({row,row}):json::array({row}));
    if(kind==2)fs::create_directories(skills/"pending");
    if(kind==3)fs::rename(staging/"prop-1"/"SKILL.md",staging/"prop-1"/"owner-renamed.md");
    if(kind==5)corrupt(staging/"prop-1"/"extra.txt","unrecorded owner data");
    if(kind==6)corrupt(staging/"prop-1"/"manifest.json","{}");
    authoring_queue queue(staging.u8string(),skills.u8string());
    CHECK(queue.list().at("read_only").get<bool>() && queue.list().contains("error"));
    CHECK(store::read(staging/"proposals.json",4*1024*1024)==raw);
    CHECK(!fs::exists(staging/("proposals.legacy-"+store::sha256(raw)+".json")));
    if(kind==5)CHECK(store::read(staging/"prop-1"/"extra.txt",65536)=="unrecorded owner data");
}
static void legacy_retry(const fs::path & root) {
    const auto staging=root/"staging",skills=root/"skills";
    authoring_queue before(staging.u8string(),skills.u8string());
    const auto raw=write_legacy(root,json::array({legacy_row("prop-1","pending","staged")}));
    before.set_failure_injector_for_tests([](const std::string & phase){
        if(phase=="after_legacy_backup")throw std::runtime_error("migration interrupted after backup");});
    std::string id,error;
    CHECK(!before.propose("new","summary","body",manifest,&id,&error));
    CHECK(store::read(staging/"proposals.json",4*1024*1024)==raw);
    const auto backup=staging/("proposals.legacy-"+store::sha256(raw)+".json");
    CHECK(store::read(backup,4*1024*1024)==raw);
    authoring_queue retry(staging.u8string(),skills.u8string());
    CHECK(!retry.list().at("read_only").get<bool>());
    CHECK(propose(retry,"new-after-retry")=="prop-2");
    CHECK(store::read(backup,4*1024*1024)==raw);
    CHECK(!fs::exists(skills/"pending"));
}
int main(int argc,char ** argv) {
    try {
        CHECK(argc==2);const auto base=fs::absolute(fs::u8path(argv[1]));
        fs::create_directories(base);
        const auto root=base/("run-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        CHECK(fs::create_directory(root));
        std::cout<<"fixture_root="<<root.u8string()<<std::endl;
        manual(root/"manual");crash_window(root/"after-intent","after_intent");
        crash_window(root/"after-publish","after_publish");
        crash_window(root/"changed-live","after_publish",true);
        damaged_stage(root/"changed-body",false);damaged_stage(root/"changed-manifest",true);
        damaged_index(root/"broken-json",false);damaged_index(root/"bad-hash",true);
        automatic(root/"automatic");automatic_trajectory(root/"automatic-trajectory");lock_and_conflict(root/"lock-conflict");
        legacy_migration(root/"legacy-valid");legacy_retry(root/"legacy-retry");
        for(int kind=0;kind<7;++kind)legacy_refusal(root/("legacy-invalid-"+std::to_string(kind)),kind);
        std::cout<<"skill authoring durability PASS checks="<<checks<<"\n";return 0;
    } catch(const std::exception & e) {std::cerr<<"skill authoring durability FAIL: "<<e.what()<<"\n";return 1;}
}
