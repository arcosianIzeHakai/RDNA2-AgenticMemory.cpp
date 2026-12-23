#include "server-skill-macro-authoring.h"
#include "server-tools.h"
#include <chrono>
#include <cstdio>

namespace fs=std::filesystem;
namespace author=server_skill_macro_authoring;
namespace discovery=server_skill_macro_discovery;
namespace durable=server_skill_storage;
using json=discovery::json;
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
        if(argc!=2)throw std::runtime_error("provide owned D: fixture base");
        const auto base=fs::absolute(fs::u8path(argv[1]));
#if defined(_WIN32)
        CHECK(base.root_name()==L"D:");
#endif
        const auto root=base/("skill-macro-authoring-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        const auto workspace=root/"workspace",skill=root/"source-skills"/"source-native-reads";
        fs::create_directories(workspace);fs::create_directories(skill);
        environment("LOCALAPPDATA",(root/"local-app-data").u8string());
        environment("APPDATA",(root/"app-data").u8string());
        environment("LLAMA_RUNTIME_WORKSPACE",workspace.u8string());
        environment("LLAMA_RUNTIME_WATCH_WORKSPACE","0");
        environment("LLAMA_RUNTIME_MODELS_DIR",(root/"no-models").u8string());
        for(const char * key:{"LLAMA_RUNTIME_EMBED_MODEL","LLAMA_RUNTIME_RERANK_MODEL","LLAMA_RUNTIME_SMALL_MODEL"})
            environment(key,(root/"no-models/absent.gguf").u8string());
        environment("LLAMA_MEMORY_ARCHIVE_DIR",(root/"archive").u8string());
        environment("LLAMA_MEMORY_ARCHIVE_RESERVE_BYTES","0");
        {
            server_tools unregistered;
        }
        CHECK(!fs::exists(root/"local-app-data"/"llama.cpp"/"rdna2-runtime"));
        std::printf("deterministic draft fixture: %s\n",root.u8string().c_str());
        durable::write_new(workspace/"input.txt","first native line\nsecond native line\n");
        const std::string body="---\nname: source-native-reads\ndescription: source native reads\n---\n# source policy\n";
        durable::write_new(skill/"SKILL.md",body);
        durable::write_new(skill/"manifest.json","{\"required_tools\":[\"read_file\",\"write_file\"],\"allowed_paths\":[\".\"],\"allow_network\":true,\"allow_script_exec\":true}");
        server_workspace_index::SkillRegistry skills;
        CHECK(skills.register_skill_dir(skill.u8string(),&error));
        server_mcp mcp;server_tools native;native.setup({"read_file"},mcp,"");
        std::map<std::string,nlohmann::json> schemas;
        for(const auto & tool:native.tools)if(tool->name=="read_file")
            schemas[tool->name]=nlohmann::json::parse(tool->get_definition().at("function").at("parameters").dump());
        CHECK(schemas.size()==1);
        const auto schema_sha=durable::sha256(nlohmann::json(schemas).dump());
        const std::string profile="draft-owner-profile";
        const discovery::argument_validator validate=[&](const std::string & tool,const json & args,std::string & why) {
            nlohmann::json definition;
            return native.preflight_read_only({profile,"draft-review","main",workspace.u8string()},tool,
                    nlohmann::json::parse(args.dump()),definition,why);
        };
        server_memory_archive::archive archive(root/"archive",32*1024*1024,0);
        server_tool_replay::adapter replay(archive);
        CHECK(replay.register_read_only_file_tool("read_file","path",workspace.u8string(),error,
                {"effective_cwd","response_type","start_line","end_line","append_loc"}));
        const discovery::scope scope{"source-native-reads",server_skill_measurement_receipts::skill_revision(skill),schema_sha,
                {"read_file","write_file"}};
        std::vector<json> candidates;
        for(unsigned turn=0;turn<2;++turn) {
            const server_memory_archive::identity id{profile,"independent-native-turn-"+std::to_string(turn),"main"};
            json messages=json::array({{{"role","user"},{"content","Read the two native lines for independent task "+std::to_string(turn)}}});
            for(int line=1;line<=2;++line) {
                const json args{{"path",(workspace/"input.txt").u8string()},{"start_line",line},{"end_line",line}};
                auto effective=args;effective["effective_cwd"]=workspace.u8string();effective["response_type"]="";effective["append_loc"]=false;
                const auto result=replay.run(id,"read_file",effective.dump(),(workspace/"input.txt").u8string(),[&] {
                    const auto actual=native.invoke_tool("read_file",nlohmann::json::parse(args.dump()));
                    CHECK(!actual.contains("error") && !actual.value("isError",false));
                    CHECK(actual.dump().find(line==1?"first native line":"second native line")!=std::string::npos);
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
            messages.push_back({{"role","assistant"},{"content","Both native reads completed."}});
            const auto captured=archive.capture_messages(id,messages);
            CHECK(captured.error.empty() && captured.source_ids.size()==messages.size());
            std::string trajectory;
            CHECK(discovery::record_native_turn(archive,id,scope,"task-"+std::to_string(turn),"turn-"+std::to_string(turn),
                    captured.source_ids,validate,trajectory,error));
            CHECK(discovery::stage_catalog_candidates(archive,scope,{id,trajectory},validate,candidates,error));
            CHECK(candidates.size()==turn);
        }
        std::vector<json> summaries;
        CHECK(discovery::list_catalog_candidates(archive,profile,summaries,error) && summaries.size()==1);
        const auto source=summaries[0].at("candidate_source_id").get<std::string>();
        const auto candidate_sha=summaries[0].at("candidate_sha256").get<std::string>();
        author::validation_context host{archive,skills,profile,schema_sha,workspace.u8string(),validate};
        author::draft draft,again;
        CHECK(author::derive(host,source,candidate_sha,draft,error));
        CHECK(author::derive(host,source,candidate_sha,again,error));
        CHECK(draft.instructions==again.instructions && draft.receipt==again.receipt);
        CHECK(draft.name=="native-chain-"+candidate_sha && draft.receipt.size()==5 && draft.receipt.at("passed")==true);
        CHECK(draft.manifest.required_tools==std::vector<std::string>({"read_file"}));
        CHECK(draft.manifest.allowed_paths.empty() && !draft.manifest.allow_network && !draft.manifest.allow_script_exec);
        CHECK(draft.instructions.find("deterministic_macro_evidence_v1")!=std::string::npos);
        CHECK(draft.instructions.find(source)!=std::string::npos && draft.instructions.find(candidate_sha)!=std::string::npos);
        CHECK(draft.instructions.find("does not claim model quality")!=std::string::npos);
        auto wrong_profile=host;wrong_profile.profile_id="another-owner-profile";
        CHECK(!author::derive(wrong_profile,source,candidate_sha,again,error));
        auto wrong_schema=host;wrong_schema.current_schema_sha256=std::string(64,'0');
        CHECK(!author::derive(wrong_schema,source,candidate_sha,again,error));
        fs::create_directories(root/"wrong-workspace");auto wrong_workspace=host;wrong_workspace.workspace=(root/"wrong-workspace").u8string();
        CHECK(!author::derive(wrong_workspace,source,candidate_sha,again,error));
        CHECK(!author::derive(host,source,std::string(64,'0'),again,error));
        server_skills_runtime::proposal proposed;
        proposed.name=draft.name;proposed.summary=draft.summary;proposed.instructions=draft.instructions;
        proposed.manifest=draft.manifest;proposed.automatic=true;proposed.version=draft.version;
        proposed.test_receipt=draft.receipt;proposed.content_sha256=draft.receipt.at("content_sha256").get<std::string>();
        CHECK(author::verify(host,proposed,error));
        auto forged=proposed;forged.manifest.allow_network=true;
        CHECK(!author::verify(host,forged,error));
        forged=proposed;forged.test_receipt["test_sha256"]=std::string(64,'0');
        CHECK(!author::verify(host,forged,error));
        forged=proposed;forged.instructions+="\nExtra unverified instruction.\n";
        forged.content_sha256=server_skills_runtime::authoring_queue::content_hash(forged.name,forged.summary,forged.instructions,forged.manifest,forged.version);
        forged.test_receipt["content_sha256"]=forged.content_sha256;
        CHECK(!author::verify(host,forged,error));
        server_skills_runtime::authoring_queue queue((root/"authoring-staging").u8string(),(root/"published-skills").u8string());
        std::string proposal_id,repeat_id;
        CHECK(!author::stage(host,queue,source,candidate_sha,proposal_id,error));
        CHECK(queue.list().at("count")==0);
        queue.set_validation_verifier([&](const server_skills_runtime::proposal & value,std::string & why) {return author::verify(host,value,why);});
        CHECK(!queue.propose_automatic(forged.name,forged.summary,forged.instructions,forged.manifest,forged.version,
                forged.test_receipt,&proposal_id,&error));
        CHECK(author::stage(host,queue,source,candidate_sha,proposal_id,error));
        CHECK(author::stage(host,queue,source,candidate_sha,repeat_id,error) && repeat_id==proposal_id && queue.list().at("count")==1);
        CHECK(queue.list().at("proposals").at(0).at("test_receipt")==draft.receipt);
        const auto exact_hash=draft.receipt.at("content_sha256").get<std::string>();
        CHECK(!queue.review(proposal_id,true,"fixture-owner","reviewed exact deterministic draft",std::string(64,'0'),&error));
        CHECK(!fs::exists(root/"published-skills"/draft.name));
        durable::write_atomic(skill/"SKILL.md",body+"Changed source policy.\n");
        CHECK(!author::verify(host,proposed,error));
        CHECK(!queue.review(proposal_id,true,"fixture-owner","stale source must refuse",exact_hash,&error));
        CHECK(!fs::exists(root/"published-skills"/draft.name));
        durable::write_atomic(skill/"SKILL.md",body);
        CHECK(queue.review(proposal_id,true,"fixture-owner","reviewed exact deterministic draft",exact_hash,&error));
        CHECK(durable::read(root/"published-skills"/draft.name/"SKILL.md",64*1024)==draft.instructions);
        const auto manifest=nlohmann::json::parse(durable::read(root/"published-skills"/draft.name/"manifest.json",64*1024));
        CHECK(manifest.at("required_tools")==nlohmann::json::array({"read_file"}) && manifest.at("allow_network")==false && manifest.at("allow_script_exec")==false);
        server_skills_runtime::authoring_queue reopened((root/"authoring-staging").u8string(),(root/"published-skills").u8string());
        reopened.set_validation_verifier([&](const server_skills_runtime::proposal & value,std::string & why) {return author::verify(host,value,why);});
        CHECK(reopened.list().at("proposals").at(0).at("state")=="approved");
        CHECK(reopened.list().at("proposals").at(0).at("reviewed_sha256")==exact_hash);
        CHECK(author::stage(host,reopened,source,candidate_sha,repeat_id,error) && repeat_id==proposal_id && reopened.list().at("count")==1);
        // A fresh hash on altered catalog review data cannot substitute for
        // the exact independently reconstructed original execution evidence.
        json changed;
        CHECK(discovery::read_catalog_candidate(archive,profile,source,candidate_sha,changed,error));
        changed["evidence"][0]["verified_chain"]["execution_refs"][0]["native_observation_source_id"]="forged-observation";
        changed["candidate_sha256"]=discovery::candidate_digest(changed);
        const server_memory_archive::identity catalog_id{profile,"runtime-skill-macro-catalog-v1","main"};
        std::string forged_source;
        CHECK(archive.append_auxiliary_event(catalog_id,catalog_id.branch_id,"tool","skill_macro_candidate_v1","review_pending",
                changed.at("candidate_sha256").get<std::string>(),changed,forged_source,error));
        CHECK(!author::derive(host,forged_source,changed.at("candidate_sha256").get<std::string>(),again,error));
        std::printf("deterministic macro authoring: PASS %u checks; native evidence, exact reconstruction, least privilege, queue/review/reopen and forgery refusal\n",checks);
        return 0;
    } catch(const std::exception & ex) {std::fprintf(stderr,"%s\n",ex.what());return 1;}
}
