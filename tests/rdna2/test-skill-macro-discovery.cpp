#include "server-skill-macro-discovery.h"
#include "server-skill-measurement-receipts.h"
#include "server-runtime-hub.h"
#include "server-tools.h"
#include "server-workspace-index.h"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <cstdio>
#include <stdexcept>
#include <thread>

namespace fs=std::filesystem;
namespace discovery=server_skill_macro_discovery;
using json=discovery::json;
using server_runtime_hub::RuntimeHub;
#define CHECK(x) do { if(!(x))throw std::runtime_error(std::string("line ")+std::to_string(__LINE__)+": "+#x+" : "+error); } while(0)
static void environment(const char * key,const std::string & value) {
#if defined(_WIN32)
    if(_putenv_s(key,value.c_str())!=0)throw std::runtime_error("cannot set fixture environment");
#else
    if(setenv(key,value.c_str(),1)!=0)throw std::runtime_error("cannot set fixture environment");
#endif
}
static void async_completed_turns(const fs::path & root) {
    std::string error;
    const auto workspace=fs::absolute(root/"workspace");fs::create_directories(workspace);
    environment("LOCALAPPDATA",(root/"local-app-data").u8string());
    environment("APPDATA",(root/"app-data").u8string());
    environment("LLAMA_RUNTIME_WORKSPACE",workspace.u8string());
    environment("LLAMA_RUNTIME_WATCH_WORKSPACE","0");
    environment("LLAMA_RUNTIME_EXTENDED_TOOLS","1");
    environment("LLAMA_RUNTIME_MODELS_DIR",(root/"no-models").u8string());
    for(const char * key:{"LLAMA_RUNTIME_EMBED_MODEL","LLAMA_RUNTIME_RERANK_MODEL","LLAMA_RUNTIME_SMALL_MODEL"})
        environment(key,(root/"no-models/absent.gguf").u8string());
    environment("LLAMA_MEMORY_ARCHIVE_DIR",(root/"archive").u8string());
    environment("LLAMA_MEMORY_ARCHIVE_RESERVE_BYTES","0");
    const auto file=workspace/"native.txt";
    {std::ofstream output(file,std::ios::binary);output<<"first line\nsecond line\n";CHECK(bool(output));}
    const auto skill=root/"skills"/"async-skill";
    fs::create_directories(skill);
    {std::ofstream output(skill/"SKILL.md",std::ios::binary);
        output<<"---\nname: async-skill\ndescription: read two native line ranges\n---\n# Native reads\n";CHECK(bool(output));}
    {std::ofstream output(skill/"manifest.json",std::ios::binary);
        output<<"{\"required_tools\":[\"read_file\"],\"allowed_paths\":[\".\"]}";CHECK(bool(output));}
    server_workspace_index::SkillRegistry catalog;
    CHECK(catalog.register_skill_dir(skill.u8string(),&error));
    const auto revision=server_skill_measurement_receipts::skill_revision(skill);
    const auto body_revision=server_skill_measurement_receipts::skill_revision(skill,false);
    const auto input_revision=server_skill_measurement_receipts::artifact_digest(file);
    server_mcp mcp;
    server_tools native;
    native.setup({"read_file"},mcp,"");
    json definitions=json::array();
    std::map<std::string,nlohmann::json> schemas;
    for(const auto & tool:native.tools)if(tool->name=="read_file") {
        const auto definition=tool->get_definition();definitions.push_back(definition);
        schemas.emplace(tool->name,nlohmann::json::parse(definition.at("function").at("parameters").dump()));
    }
    CHECK(definitions.size()==1);
    const auto schema_digest=server_skill_storage::sha256(nlohmann::json(schemas).dump());
    server_memory_archive::archive archive(root/"archive",32*1024*1024,0);
    server_tool_replay::adapter replay(archive);
    CHECK(replay.register_read_only_file_tool("read_file","path",workspace.u8string(),error,
        {"effective_cwd","response_type","start_line","end_line","append_loc"}));
    struct completed {server_memory_archive::identity id;json messages;std::vector<std::string> sources;};
    const auto capture=[&](const std::string & conversation,bool final) {
        completed turn{{"macro-async-profile",conversation,"main"},json::array(),{}};
        turn.messages.push_back({{"role","user"},{"content","Read both native line ranges for "+conversation}});
        for(int line=1;line<=2;++line) {
            const json wire{{"path",file.u8string()},{"start_line",line},{"end_line",line}};
            auto effective=wire;
            effective["append_loc"]=false;effective["effective_cwd"]=workspace.u8string();effective["response_type"]="";
            const auto result=replay.run(turn.id,"read_file",effective.dump(),file.u8string(),[&] {
                const auto actual=native.invoke_tool("read_file",nlohmann::json::parse(wire.dump()));
                CHECK(!actual.contains("error") && !actual.value("isError",false));
                CHECK(actual.dump().find(line==1?"first line":"second line")!=std::string::npos);
                return actual.dump();
            });
            CHECK(result.ok && !result.receipt.replayed);
            std::string observation;
            // Observation preserves the actual wire order; the transcript may
            // serialize the same object in another order without changing it.
            const json observed_wire{{"end_line",line},{"path",file.u8string()},{"start_line",line}};
            CHECK(observed_wire.dump()!=wire.dump());
            CHECK(discovery::observe_native_execution(archive,turn.id,"read_file",observed_wire,result.receipt,observation,error));
            json preserved;
            CHECK(archive.get_json_bounded(turn.id,turn.id.branch_id,observation,64*1024,preserved,error));
            CHECK(preserved.at("wire_args").dump()==observed_wire.dump());
            const auto call=conversation+"-call-"+std::to_string(line);
            turn.messages.push_back({{"role","assistant"},{"content",nullptr},{"tool_calls",json::array({
                {{"id",call},{"type","function"},{"function",{{"name","read_file"},{"arguments",wire.dump()}}}}})}});
            turn.messages.push_back({{"role","tool"},{"name","read_file"},{"tool_call_id",call},
                {"content",server_tool_replay::make_transcript_result_envelope(result.bytes,result.receipt)}});
        }
        if(final)turn.messages.push_back({{"role","assistant"},{"content","Both native line ranges were read."}});
        turn.messages.push_back({{"role","user"},{"content","Continue with the next completed task."}});
        const auto captured=archive.capture_messages(turn.id,turn.messages);
        CHECK(captured.error.empty() && captured.branch_id==turn.id.branch_id);
        CHECK(captured.source_ids.size()==turn.messages.size());turn.sources=captured.source_ids;
        return turn;
    };
    const auto a=capture("async-completed-a",true),b=capture("async-completed-b",true);
    const auto unfinished=capture("async-without-final",false);
    CHECK(!discovery::enqueue_completed_turn(archive,unfinished.id,unfinished.sources,unfinished.messages,definitions,catalog));
    const auto denied_skill=root/"denied-skills"/"denied-skill";fs::create_directories(denied_skill);
    {std::ofstream output(denied_skill/"SKILL.md",std::ios::binary);output<<"# denied native reads\n";CHECK(bool(output));}
    {std::ofstream output(denied_skill/"manifest.json",std::ios::binary);output<<"{\"required_tools\":[]}";CHECK(bool(output));}
    server_workspace_index::SkillRegistry denied;
    CHECK(denied.register_skill_dir(denied_skill.u8string(),&error));
    CHECK(!discovery::enqueue_completed_turn(archive,a.id,a.sources,a.messages,definitions,denied));
    CHECK(discovery::enqueue_completed_turn(archive,a.id,a.sources,a.messages,definitions,catalog));
    CHECK(discovery::enqueue_completed_turn(archive,a.id,a.sources,a.messages,definitions,catalog));
    CHECK(discovery::enqueue_completed_turn(archive,b.id,b.sources,b.messages,definitions,catalog));
    json found;const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(10);
    while(std::chrono::steady_clock::now()<deadline && found.is_null()) {
        std::vector<json> summaries;
        CHECK(discovery::list_catalog_candidates(archive,a.id.profile_id,summaries,error));
        for(const auto & summary:summaries) {
            CHECK(summary.at("scope").at("skill")!="denied-skill");
            if(summary.at("scope").at("skill")=="async-skill" &&
                    summary.at("scope").at("skill_revision_sha256")==revision)found=summary;
        }
        if(found.is_null())std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    CHECK(!found.is_null() && found.at("independent_successes")==2 && found.at("requires_review")==true);
    const server_memory_archive::identity catalog_id{a.id.profile_id,
        found.at("catalog_conversation_id").get<std::string>(),found.at("catalog_branch_id").get<std::string>()};
    json full;
    CHECK(archive.get_json_bounded(catalog_id,catalog_id.branch_id,found.at("candidate_source_id").get<std::string>(),
        1024*1024,full,error));
    CHECK(discovery::candidate_digest(full)==found.at("candidate_sha256").get<std::string>());
    CHECK(full.at("scope").at("skill_revision_sha256")==revision && full.at("steps").size()==2);
    CHECK(full.at("scope").at("tool_schema_sha256")==schema_digest);
    std::set<std::string> conversations;
    for(const auto & evidence:full.at("evidence"))conversations.insert(evidence.at("conversation_id").get<std::string>());
    CHECK(conversations==std::set<std::string>({a.id.conversation_id,b.id.conversation_id}));
    CHECK(server_skill_measurement_receipts::skill_revision(skill)==revision);
    CHECK(server_skill_measurement_receipts::artifact_digest(file)==input_revision);
    const discovery::argument_validator validate=[&](const std::string & tool,const json & args,std::string & why) {
        nlohmann::json definition;
        const server_tools::read_only_scope review_scope{a.id.profile_id,"async-review","main",workspace.u8string()};
        return native.preflight_read_only(review_scope,tool,nlohmann::json::parse(args.dump()),definition,why);
    };
    const auto source=found.at("candidate_source_id").get<std::string>();
    const auto digest=found.at("candidate_sha256").get<std::string>();
    json exact;
    CHECK(discovery::read_catalog_candidate(archive,a.id.profile_id,source,digest,exact,error));
    CHECK(exact==full);
    const auto macro_path=skill/"macros.json";
    json approved;
    const auto approve=[&](const std::string & expected,const std::string & schema,const std::string & directory,
            const std::string & name,const std::string & reviewer="fixture-owner",const std::string & note="reviewed exact native chain") {
        return discovery::approve_catalog_candidate(archive,a.id.profile_id,source,expected,catalog,name,
            reviewer,note,schema,directory,validate,64*1024,approved,error);
    };
    CHECK(!approve(std::string(64,'0'),schema_digest,workspace.u8string(),"read-two-lines"));
    CHECK(!fs::exists(macro_path));
    CHECK(!approve(digest,std::string(64,'0'),workspace.u8string(),"read-two-lines"));
    CHECK(!fs::exists(macro_path));
    fs::create_directories(root/"wrong-workspace");
    CHECK(!approve(digest,schema_digest,fs::absolute(root/"wrong-workspace").u8string(),"read-two-lines"));
    CHECK(!fs::exists(macro_path));
    CHECK(!approve(digest,schema_digest,workspace.u8string(),"../invalid-name"));
    CHECK(!fs::exists(macro_path));
    CHECK(approve(digest,schema_digest,workspace.u8string(),"read-two-lines"));
    CHECK(approved.at("published")==true && approved.at("already_published")==false);
    const auto bytes=server_skill_storage::read(macro_path,64*1024);
    const auto document=nlohmann::json::parse(bytes);
    const auto & published=document.at("macros").at("read-two-lines");
    CHECK(published.at("steps").dump()==full.at("steps").dump());
    const auto & review=published.at("review");
    CHECK(review.at("reviewer")=="fixture-owner" && review.at("note")=="reviewed exact native chain");
    CHECK(review.at("candidate_sha256")==digest && review.at("candidate_source_id")==source);
    CHECK(review.at("prior_skill_revision_sha256")==revision && review.at("skill_body_revision_sha256")==body_revision);
    CHECK(review.at("tool_schema_sha256")==schema_digest && review.at("workspace_root")==fs::canonical(workspace).u8string());
    CHECK(approve(digest,schema_digest,workspace.u8string(),"read-two-lines"));
    CHECK(approved.at("already_published")==true && server_skill_storage::read(macro_path,64*1024)==bytes);
    CHECK(!approve(digest,schema_digest,workspace.u8string(),"read-two-lines","another-owner","different definition review"));
    CHECK(error.find("another definition")!=std::string::npos && server_skill_storage::read(macro_path,64*1024)==bytes);
    auto & hub=RuntimeHub::instance();
    hub.ensure_initialized(workspace.u8string(),(root/"local-app-data").u8string());
    CHECK(hub.skill_registry().register_skill_dir(skill.u8string(),&error));
    size_t dispatches=0;bool alter_schema=false;
    struct clear_callbacks {RuntimeHub & hub;~clear_callbacks(){hub.set_scoped_server_tools(nullptr,nullptr);}} clear{hub};
    hub.set_scoped_server_tools(
        [&](const RuntimeHub::scoped_tool_context & scope,const std::string & tool,const nlohmann::json & args,
                nlohmann::json & definition,std::string & why) {
            const bool ok=native.preflight_read_only({scope.profile_id,scope.conversation_id,scope.branch_id,scope.working_directory},
                tool,args,definition,why);
            if(ok && alter_schema)definition["function"]["parameters"]["description"]="changed native schema";
            return ok;
        },
        [&](const RuntimeHub::scoped_tool_context & scope,const std::string & tool,const nlohmann::json & args) {
            ++dispatches;
            CHECK(scope.profile_id==a.id.profile_id && scope.working_directory==workspace.u8string());
            return native.invoke_read_only_scoped({scope.profile_id,scope.conversation_id,scope.branch_id,scope.working_directory},tool,args);
        });
    size_t runs=0;
    const auto run=[&](const std::string & profile) {
        // Keep deliberate refusal cases independent of the per-conversation
        // consecutive-error guard, which is not under test here.
        return hub.execute_tool(profile,"async-approved-execution-"+std::to_string(++runs),"main","run_skill_macro",
            {{"skill","async-skill"},{"macro","read-two-lines"},{"args",nlohmann::json::object()}},false);
    };
    const auto successful=run(a.id.profile_id);
    error=successful.dump();
    CHECK(successful.value("ok",false) && successful.at("results").size()==2 && dispatches==2);
    CHECK(successful.at("results").at(0).dump().find("first line")!=std::string::npos);
    CHECK(successful.at("results").at(1).dump().find("second line")!=std::string::npos);
    const auto wrong_profile=run("another-profile");
    CHECK(!wrong_profile.value("ok",false) && dispatches==2);
    CHECK(wrong_profile.value("error",std::string()).find("profile or workspace differs")!=std::string::npos);
    alter_schema=true;
    const auto changed_schema=run(a.id.profile_id);
    CHECK(!changed_schema.value("ok",false) && dispatches==2);
    CHECK(changed_schema.value("error",std::string()).find("tool schemas changed")!=std::string::npos);
    alter_schema=false;
    // Keep required_tools identical: the body/manifest hash must still detect
    // this owner policy change on an otherwise exact idempotent retry.
    server_skill_storage::write_atomic(skill/"manifest.json",
        "{\"required_tools\":[\"read_file\"],\"allowed_paths\":[\"notes\"]}");
    CHECK(!approve(digest,schema_digest,workspace.u8string(),"read-two-lines"));
    CHECK(server_skill_storage::read(macro_path,64*1024)==bytes);
    const auto changed_manifest=run(a.id.profile_id);
    error=changed_manifest.dump();
    CHECK(!changed_manifest.value("ok",false) && dispatches==2);
    CHECK(changed_manifest.value("error",std::string())=="unknown macro: async-skill/read-two-lines");
    CHECK(server_skill_measurement_receipts::artifact_digest(file)==input_revision);
    std::puts("macro async worker: real native schemas/reads, completed turns, current skill revision and persisted candidate passed");
    std::puts("macro approval: exact digest/schema/workspace/literal steps, idempotence and changed manifest refusal passed");
    std::puts("macro reviewed execution: real scoped native dispatch and current profile/schema/manifest refusal passed");
}
int main(int argc,char ** argv) {
    std::string error;
    try {
        if(argc!=2)throw std::runtime_error("provide owned D: fixture root");
        const fs::path base=fs::absolute(argv[1]);
        if(base.root_name()!=L"D:")throw std::runtime_error("fixture root must be on D:");
        const auto root=base/("skill-macro-discovery-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        std::printf("macro discovery fixture: %s\n",root.u8string().c_str());
        fs::create_directories(root/"workspace");CHECK(fs::is_directory(root/"workspace"));
        const auto file=fs::canonical(root/"workspace")/"fixture.txt";
        server_memory_archive::archive archive(root/"archive",32*1024*1024,0);
        const server_memory_archive::identity id{"macro-profile","macro-conversation-"+
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()),"macro-branch"};
        auto active_id=id;
        server_tool_replay::adapter replay(archive);
        for(const auto & tool:{"read_alpha","read_beta"})CHECK(replay.register_read_only_file_tool(tool,"path",(root/"workspace").u8string(),error,{"mode"}));
        const discovery::scope scoped{"fixture-skill",std::string(64,'a'),std::string(64,'b'),{"read_alpha","read_beta"}};
        auto validate=[](const std::string &,const json & args,std::string &) {
            return args.is_object() && args.size()==1 && args.contains("path") && args.at("path").is_string();
        };
        std::vector<server_tool_replay::replay_receipt> last_receipts;
        std::vector<std::string> last_sources;
        json transcript=json::array();
        auto turn=[&](const std::string & task,const std::string & turn_id,unsigned version,bool fresh=true,bool normalized=false) {
            {std::ofstream output(file,std::ios::binary|std::ios::trunc);output<<"version-"<<version;}
            json messages=json::array();last_receipts.clear();
            unsigned index=0;
            for(const auto & tool:{"read_alpha","read_beta"}) {
                const json args={{"path",file.u8string()}};
                json effective=args;
                if(normalized)effective["mode"]="default";
                const auto result=replay.run(active_id,tool,effective.dump(),file.u8string(),[&](){return json({{"version",version}}).dump();});
                CHECK(result.ok);last_receipts.push_back(result.receipt);
                if(fresh) {
                    CHECK(!result.receipt.replayed);
                    std::string observed;
                    CHECK(discovery::observe_native_execution(archive,active_id,tool,args,result.receipt,observed,error));
                    CHECK(!observed.empty());
                }
                if(!fresh)last_receipts.back().replayed=true;
                const std::string call_id=turn_id+"-"+std::to_string(index++);
                messages.push_back({{"role","assistant"},{"content",nullptr},{"tool_calls",json::array({
                    {{"id",call_id},{"type","function"},{"function",{{"name",tool},{"arguments",args.dump()}}}}})}});
                messages.push_back({{"role","tool"},{"name",tool},{"tool_call_id",call_id},
                    {"content",server_tool_replay::make_transcript_result_envelope(result.bytes,result.receipt)}});
            }
            for(const auto & message:messages)transcript.push_back(message);
            const auto captured=archive.capture_messages(active_id,transcript);
            CHECK(captured.error.empty() && captured.branch_id==active_id.branch_id);
            CHECK(captured.source_ids.size()>=messages.size());
            last_sources.assign(captured.source_ids.end()-messages.size(),captured.source_ids.end());
            std::string receipt;
            const bool ok=normalized ? discovery::record_native_turn(archive,active_id,scoped,task,turn_id,last_sources,validate,receipt,error) :
                    discovery::record_verified_turn(archive,active_id,active_id.branch_id,scoped,task,turn_id,last_sources,last_receipts,validate,receipt,error);
            if(fresh)CHECK(ok);
            else CHECK(!ok && receipt.empty());
            return receipt;
        };
        const auto first=turn("task-a","turn-a",1);
        const auto second=turn("task-b","turn-b",2);
        std::vector<json> candidates;
        CHECK(discovery::discover(archive,id,id.branch_id,scoped,{first},validate,candidates,error) && candidates.empty());
        CHECK(discovery::discover(archive,id,id.branch_id,scoped,{first,first},validate,candidates,error) && candidates.empty());
        CHECK(discovery::discover(archive,id,id.branch_id,scoped,{first,second},validate,candidates,error));
        CHECK(candidates.size()==1 && candidates[0].at("steps").size()==2 && candidates[0].at("requires_review")==true);
        const auto candidate=candidates[0];
        {std::ofstream output(root/"candidate.json",std::ios::binary);output<<candidate.dump(2);CHECK(bool(output));}
        CHECK(candidate.at("candidate_sha256")==discovery::candidate_digest(candidate));
        CHECK(candidate.at("independent_successes")==2 && candidate.at("evidence").size()==2);
        CHECK(discovery::discover(archive,id,id.branch_id,scoped,{second,first},validate,candidates,error) && candidates[0]==candidate);
        auto altered=candidate;altered["steps"][0]["args"]["path"]="changed";
        CHECK(discovery::candidate_digest(altered)!=candidate.at("candidate_sha256").get<std::string>());
        auto wrong_scope=scoped;wrong_scope.tool_schema_sha256=std::string(64,'c');
        CHECK(!discovery::discover(archive,id,id.branch_id,wrong_scope,{first,second},validate,candidates,error) && candidates.empty());
        turn("task-c","turn-c",3,false);
        std::string refused;
        CHECK(!discovery::record_verified_turn(archive,id,id.branch_id,scoped,"task-forged","turn-forged",last_sources,{},validate,refused,error));
        const auto same_task=turn("task-a","turn-d",4);
        CHECK(discovery::discover(archive,id,id.branch_id,scoped,{first,same_task},validate,candidates,error) && candidates.empty());
        auto denied=[](const std::string &,const json &,std::string & why){why="schema changed";return false;};
        CHECK(!discovery::discover(archive,id,id.branch_id,scoped,{first,second},denied,candidates,error) && candidates.empty());
        // A later failed call cannot disappear and create a successful chain.
        transcript.push_back({{"role","assistant"},{"content",nullptr},{"tool_calls",json::array({
            {{"id","failed-call"},{"type","function"},{"function",{{"name","read_alpha"},{"arguments",json({{"path",file.u8string()}}).dump()}}}}})}});
        transcript.push_back({{"role","tool"},{"name","read_alpha"},{"tool_call_id","failed-call"},
            {"is_error",true},{"content","failed"}});
        const auto failed=archive.capture_messages(id,transcript);
        CHECK(failed.error.empty());
        auto source_set=last_sources;
        source_set.push_back(failed.source_ids.at(failed.source_ids.size()-2));
        source_set.push_back(failed.source_ids.back());
        CHECK(!discovery::record_verified_turn(archive,id,id.branch_id,scoped,"task-failed","turn-failed",source_set,last_receipts,validate,refused,error));
        // An independent conversation can verify the same literal chain with
        // unchanged file content. Never force another execution in the old
        // conversation merely to gather a second discovery sample.
        active_id.conversation_id += "-independent";
        transcript=json::array();
        const auto other=turn("task-a","turn-d",4);
        const std::vector<discovery::trajectory_reference> scoped_refs={{id,same_task},{active_id,other}};
        CHECK(discovery::discover_across_conversations(archive,id.profile_id,scoped,scoped_refs,validate,candidates,error));
        CHECK(candidates.size()==1 && candidates[0].at("independent_successes")==2);
        auto wrong_profile=scoped_refs;
        wrong_profile.back().identity.profile_id="other-profile";
        CHECK(!discovery::discover_across_conversations(archive,id.profile_id,scoped,wrong_profile,validate,candidates,error));
        CHECK(candidates.empty());
        // Native dispatch may normalize defaults for replay without changing
        // the actual model call. Durable fresh observations bind both forms.
        active_id.conversation_id += "-normalized-a";
        transcript=json::array();
        const auto native_a_id=active_id;
        const auto native_a=turn("native-a","native-turn-a",4,true,true);
        active_id.conversation_id += "-normalized-b";
        transcript=json::array();
        const auto native_b=turn("native-b","native-turn-b",4,true,true);
        CHECK(discovery::discover_across_conversations(archive,id.profile_id,scoped,
                {{native_a_id,native_a},{active_id,native_b}},validate,candidates,error));
        CHECK(candidates.size()==1 && candidates[0].at("independent_successes")==2);
        CHECK(candidates[0].at("steps").at(0).at("args").size()==1);
        CHECK(!candidates[0].at("evidence").at(0).at("verified_chain").at("execution_refs").at(0).at("native_observation_source_id").get<std::string>().empty());
        CHECK(discovery::stage_catalog_candidates(archive,scoped,{native_a_id,native_a},validate,candidates,error));
        CHECK(candidates.empty());
        CHECK(discovery::stage_catalog_candidates(archive,scoped,{active_id,native_b},validate,candidates,error));
        CHECK(candidates.size()==1);
        const auto staged_digest=candidates[0].at("candidate_sha256").get<std::string>();
        std::vector<json> summaries;
        CHECK(discovery::list_catalog_candidates(archive,id.profile_id,summaries,error));
        CHECK(summaries.size()==1 && summaries[0].at("candidate_sha256")==staged_digest);
        const server_memory_archive::identity catalog{id.profile_id,summaries[0].at("catalog_conversation_id").get<std::string>(),
                summaries[0].at("catalog_branch_id").get<std::string>()};
        json full_candidate;
        CHECK(archive.get_json_bounded(catalog,catalog.branch_id,summaries[0].at("candidate_source_id").get<std::string>(),
                1024*1024,full_candidate,error));
        CHECK(discovery::candidate_digest(full_candidate)==staged_digest);
        CHECK(discovery::list_catalog_candidates(archive,"other-profile",summaries,error) && summaries.empty());
        async_completed_turns(root/"async-worker");
        std::puts("macro discovery: verified real archive/replay receipts, independent tasks, exact args, scope, digest and replay exclusions passed");
        return 0;
    } catch(const std::exception & ex) {std::fprintf(stderr,"%s\n",ex.what());return 1;}
}
