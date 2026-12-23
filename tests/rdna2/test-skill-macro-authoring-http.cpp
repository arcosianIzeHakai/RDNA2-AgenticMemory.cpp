#include "server-runtime-hub.h"
#include "server-skill-macro-authoring.h"
#include "server-tools.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>

namespace fs=std::filesystem;
namespace discovery=server_skill_macro_discovery;
namespace durable=server_skill_storage;
using json=discovery::json;
using njson=nlohmann::json;
using server_runtime_hub::RuntimeHub;
static unsigned checks=0;
#define CHECK(value) do {++checks;if(!(value))throw std::runtime_error(std::to_string(__LINE__)+": " #value " : "+error);}while(false)
static void environment(const char * key,const std::string & value) {
#if defined(_WIN32)
    if(_putenv_s(key,value.c_str()))throw std::runtime_error("fixture environment failed");
#else
    if(setenv(key,value.c_str(),1))throw std::runtime_error("fixture environment failed");
#endif
}
int main(int argc,char ** argv) {
    std::string error;
    try {
        if(argc!=2)throw std::runtime_error("provide private D: fixture base");
        const auto base=fs::absolute(fs::u8path(argv[1]));
#if defined(_WIN32)
        CHECK(base.root_name()==L"D:");
#endif
        const auto root=base/("skill-authoring-http-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        const auto workspace=root/"workspace",skill=workspace/".agents"/"skills"/"source-native-reads";
        fs::create_directories(skill);
        std::printf("automatic skill host fixture: %s\n",root.u8string().c_str());
        durable::write_new(workspace/"input.txt","first host line\nsecond host line\n");
        const std::string body="---\nname: source-native-reads\ndescription: host source reads\n---\n# source host policy\n";
        durable::write_new(skill/"SKILL.md",body);
        durable::write_new(skill/"manifest.json","{\"required_tools\":[\"read_file\",\"write_file\"],\"allowed_paths\":[\".\"]}");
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
        environment("BELLAMA_DOD_REVIEWER_TOKEN","synthetic-skill-reviewer-fixture-token");
        const auto initial_staging=root/"local-app-data"/"llama.cpp"/"rdna2-runtime"/"skill-authoring";
        {
            server_skills_runtime::authoring_queue legacy(initial_staging.u8string(),(workspace/".agents"/"skills").u8string());
            server_workspace_index::SkillCapabilityManifest manifest;
            std::string legacy_id;
            CHECK(legacy.propose("preexisting-owner-draft","preexisting manual row","# Existing owner content\n",manifest,&legacy_id,&error));
        }
        auto & hub=RuntimeHub::instance();hub.ensure_initialized(workspace.u8string());
        CHECK(hub.skill_registry().register_skill_dir(skill.u8string(),&error));
        server_mcp mcp;server_tools native;native.setup({"read_file"},mcp,"");
        std::atomic<bool> changed_schema{false};std::atomic<unsigned> preflights{0},executions{0};
        struct callback_guard {RuntimeHub & hub;~callback_guard(){hub.set_scoped_server_tools(nullptr,nullptr);}} guard{hub};
        const auto install=[&] {
            hub.set_scoped_server_tools(
                [&](const RuntimeHub::scoped_tool_context & scope,const std::string & name,const njson & args,njson & definition,std::string & why) {
                    ++preflights;
                    const bool ok=native.preflight_read_only({scope.profile_id,scope.conversation_id,scope.branch_id,scope.working_directory},
                            name,args,definition,why);
                    if(ok && changed_schema.load())definition["function"]["parameters"]["description"]="changed schema";
                    return ok;
                },
                [&](const RuntimeHub::scoped_tool_context & scope,const std::string & name,const njson & args) {
                    ++executions;
                    return native.invoke_read_only_scoped({scope.profile_id,scope.conversation_id,scope.branch_id,scope.working_directory},name,args);
                });
        };
        install();
        json definitions=json::array();
        for(const auto & tool:native.tools)if(tool->name=="read_file")definitions.push_back(tool->get_definition());
        CHECK(definitions.size()==1);
        const std::string profile="automatic-host-profile";
        server_memory_archive::archive archive(root/"archive",32*1024*1024,0);
        server_tool_replay::adapter replay(archive);
        CHECK(replay.register_read_only_file_tool("read_file","path",workspace.u8string(),error,
                {"effective_cwd","response_type","start_line","end_line","append_loc"}));
        for(unsigned turn=0;turn<2;++turn) {
            const server_memory_archive::identity id{profile,"completed-host-turn-"+std::to_string(turn),"main"};
            json messages=json::array({{{"role","user"},{"content","Read both host lines for task "+std::to_string(turn)}}});
            for(int line=1;line<=2;++line) {
                const json args{{"path",(workspace/"input.txt").u8string()},{"start_line",line},{"end_line",line}};
                auto effective=args;effective["effective_cwd"]=workspace.u8string();effective["response_type"]="";effective["append_loc"]=false;
                const auto result=replay.run(id,"read_file",effective.dump(),(workspace/"input.txt").u8string(),[&] {
                    const auto actual=native.invoke_tool("read_file",njson::parse(args.dump()));
                    CHECK(!actual.contains("error") && !actual.value("isError",false));
                    return actual.dump();
                });
                CHECK(result.ok && !result.receipt.replayed);
                std::string observation;
                CHECK(discovery::observe_native_execution(archive,id,"read_file",args,result.receipt,observation,error));
                const auto call="call-"+std::to_string(line);
                messages.push_back({{"role","assistant"},{"content",nullptr},{"tool_calls",json::array({
                    {{"id",call},{"type","function"},{"function",{{"name","read_file"},{"arguments",args.dump()}}}}})}});
                messages.push_back({{"role","tool"},{"name","read_file"},{"tool_call_id",call},
                    {"content",server_tool_replay::make_transcript_result_envelope(result.bytes,result.receipt)}});
            }
            messages.push_back({{"role","assistant"},{"content","Both host lines read."}});
            messages.push_back({{"role","user"},{"content","Next independent task."}});
            const auto captured=archive.capture_messages(id,messages);
            CHECK(captured.error.empty() && captured.source_ids.size()==messages.size());
            CHECK(discovery::enqueue_completed_turn(archive,id,captured.source_ids,messages,definitions,hub.skill_registry()));
        }
        const auto http=[&](const njson & request,int status,const std::map<std::string,std::string> & headers=std::map<std::string,std::string>{}) {
            const auto reply=hub.handle_http("POST","/v1/runtime",njson{{"op","skills.author"},{"params",request}}.dump(),njson::object(),headers);
            error=reply.body;CHECK(reply.status==status);return njson::parse(reply.body);
        };
        njson staged;const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(20);
        while(staged.is_null() && std::chrono::steady_clock::now()<deadline) {
            const auto listed=http({{"action","list"}},200);
            for(const auto & row:listed.at("proposals"))if(row.value("automatic",false))staged=row;
            if(staged.is_null())std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        CHECK(!staged.is_null() && staged.at("state")=="staged" && preflights.load()>0 && executions.load()==0);
        const auto id=staged.at("id").get<std::string>(),name=staged.at("name").get<std::string>();
        const auto hash=staged.at("content_sha256").get<std::string>();
        const auto exact=http({{"action","read"},{"id",id}},200);
        const auto locator=exact.at("evidence_locator");
        CHECK(locator.at("profile_id")==profile && locator.at("kind")=="deterministic_macro_evidence_v1");
        CHECK(exact.at("instructions").get<std::string>().find("does not claim model quality")!=std::string::npos);
        CHECK(exact.at("required_tools")==njson::array({"read_file"}) && exact.at("allow_network")==false && exact.at("allow_script_exec")==false);
        CHECK(!fs::exists(workspace/".agents"/"skills"/name));
        njson review{{"action","review"},{"id",id},{"approve",true},{"profile_id",profile},{"content_sha256",hash},
                {"reviewer","body-cannot-authenticate"},{"note","reviewed exact automatic host draft"}};
        CHECK(!http(review,403).at("ok").get<bool>());
        CHECK(!http(review,403,{{"Authorization","Bearer invalid-token"}}).at("ok").get<bool>());
        const std::map<std::string,std::string> authenticated{{"Authorization","Bearer synthetic-skill-reviewer-fixture-token"}};
        auto invalid=review;invalid.erase("content_sha256");CHECK(!http(invalid,400,authenticated).at("ok").get<bool>());
        invalid=review;invalid["content_sha256"]=std::string(64,'0');CHECK(!http(invalid,400,authenticated).at("ok").get<bool>());
        invalid=review;invalid["profile_id"]="another-profile";CHECK(!http(invalid,400,authenticated).at("ok").get<bool>());
        changed_schema=true;CHECK(!http(review,400,authenticated).at("ok").get<bool>());changed_schema=false;
        durable::write_atomic(skill/"SKILL.md",body+"Changed source body.\n");
        CHECK(!http(review,400,authenticated).at("ok").get<bool>());
        CHECK(!fs::exists(workspace/".agents"/"skills"/name));
        durable::write_atomic(skill/"SKILL.md",body);
        CHECK(http(review,200,authenticated).at("ok").get<bool>());
        CHECK(durable::read(workspace/".agents"/"skills"/name/"SKILL.md",64*1024)==exact.at("instructions").get<std::string>());
        const auto published=njson::parse(durable::read(workspace/".agents"/"skills"/name/"proposal-review.json",128*1024)).at("payload");
        CHECK(published.at("reviewer")=="env:BELLAMA_DOD_REVIEWER_TOKEN" && published.at("reviewed_sha256")==hash);
        server_workspace_index::SkillEntry entry;CHECK(hub.skill_registry().get_skill(name,entry));
        const njson import{{"action","stage_candidate"},{"profile_id",profile},
                {"candidate_source_id",locator.at("candidate_source_id")},{"candidate_sha256",locator.at("candidate_sha256")}};
        CHECK(http(import,200).at("id")==id && http({{"action","list"}},200).at("count")==2);
        hub.set_scoped_server_tools(nullptr,nullptr);
        CHECK(!http(import,400).at("ok").get<bool>());
        std::vector<json> candidates;
        CHECK(discovery::list_catalog_candidates(archive,profile,candidates,error) && !candidates.empty());
        install();CHECK(http(import,200).at("id")==id);
        // Manual owner-authored review remains compatible with the legacy
        // named reviewer/note request and its original hash-bound staging.
        const auto manual=http({{"action","propose"},{"name","manual-owner-skill"},{"summary","manual regression"},
                {"instructions","---\nname: manual-owner-skill\ndescription: manual regression\n---\n# manual body\n"}},200);
        CHECK(http({{"action","review"},{"id",manual.at("id")},{"approve",true},{"reviewer","legacy-owner"},{"note","manual review"}},200).at("ok").get<bool>());
        CHECK(fs::exists(workspace/".agents"/"skills"/"manual-owner-skill"/"SKILL.md"));
        CHECK(executions.load()==0);
        const auto original_listing=http({{"action","list"}},200);
        CHECK(original_listing.at("count")==3 && fs::equivalent(fs::u8path(original_listing.at("staging_root").get<std::string>()),initial_staging));
        const auto routing_path=initial_staging/"workspace-routing.json";
        const auto routing_bytes=durable::read(routing_path,16*1024);
        CHECK(njson::parse(routing_bytes).at("payload").at("preexisting_legacy_rows_unassigned")==true);
        const auto workspace_b=root/"second-workspace";fs::create_directories(workspace_b);
        environment("LLAMA_RUNTIME_WORKSPACE",workspace_b.u8string());hub.ensure_initialized(workspace_b.u8string());
        const auto second_listing=http({{"action","list"}},200);
        CHECK(second_listing.at("count")==0 && second_listing.at("staging_root")!=original_listing.at("staging_root"));
        const auto second=http({{"action","propose"},{"name","second-workspace-skill"},{"summary","workspace isolation"},
                {"instructions","# Second workspace only\n"}},200);
        CHECK(http({{"action","review"},{"id",second.at("id")},{"approve",true},{"reviewer","legacy-owner"},{"note","second workspace review"}},200).at("ok").get<bool>());
        CHECK(fs::exists(workspace_b/".agents"/"skills"/"second-workspace-skill"/"SKILL.md"));
        CHECK(!fs::exists(workspace/".agents"/"skills"/"second-workspace-skill"));
        environment("LLAMA_RUNTIME_WORKSPACE",workspace.u8string());hub.ensure_initialized(workspace.u8string());
        const auto returned=http({{"action","list"}},200);
        CHECK(returned.at("count")==3 && returned.at("staging_root")==original_listing.at("staging_root"));
        CHECK(durable::read(workspace/".agents"/"skills"/name/"SKILL.md",64*1024)==exact.at("instructions").get<std::string>());
        durable::write_atomic(routing_path,"{corrupt workspace routing");
        CHECK(http({{"action","list"}},200).contains("automatic_error"));
        CHECK(!http(import,400).at("ok").get<bool>());
        CHECK(durable::read(routing_path,16*1024)=="{corrupt workspace routing");
        CHECK(http({{"action","list"}},200).at("count")==3);
        durable::write_atomic(routing_path,routing_bytes);
        std::printf("automatic skill host: PASS %u checks; real background staging, authenticated exact review, current proof, native lifetime and legacy manual compatibility\n",checks);
        return 0;
    } catch(const std::exception & ex) {std::fprintf(stderr,"%s\n",ex.what());return 1;}
}
