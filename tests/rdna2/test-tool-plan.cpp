#include "server-tool-artifacts.h"
#include "server-tool-plan.h"
#include "hash/hash.h"
#include <iostream>
#include <filesystem>

using nlohmann::json;
using namespace server_tool_evolution;
int main(int argc,char ** argv) {
    if(argc!=2) return 2;
    int checks=0;
    auto check=[&](bool ok,const std::string & message){if(!ok) throw std::runtime_error(message);++checks;};
    try {
        auto bad=[&](const std::string & text){try{server_tool_plan::parse(text);return false;}catch(...){return true;}};
        check(bad(R"({"tool":"x","tool":"y","arguments":{}})"),"duplicate tool");
        check(bad(R"({"tool":"x","arguments":{"a":1,"a":2}})"),"nested duplicate");
        check(bad(R"({"tool":"x","arguments":{},"extra":1})"),"extra field");
        check(bad(R"({"tool":"x","arguments":[]})"),"nonobject args");
        check(bad(std::string(65536,' ')),"oversized");
        check(bad("{"),"malformed");
        check(bad(std::string(70,'[')+"0"+std::string(70,']')),"deep");
        for(const auto & cap:{"workspace_write","process_exec","network_local","memory_write"}) check(server_tool_plan::capability(cap),"declared planner");
        server_tool_artifacts::options o;
        o.private_root=std::string(argv[1])+"/durable";
        o.worker_exe="D:/Codex/work/RDNA2-16GB-Runtime/work/tool-worker-1273/cmake-bin/llama-tool-worker.exe";
        o.llvm_root="D:/Codex/work/RDNA2-16GB-Runtime/toolchain/rocm-10.2.0-gfx103x/lib/llvm";
        o.msvc_root="C:/Program Files (x86)/Microsoft Visual Studio/18/BuildTools/VC/Tools/MSVC/14.51.36231";
        o.sdk_root="C:/Program Files (x86)/Windows Kits/10";o.sdk_version="10.0.26100.0";
        o.nlohmann_header="D:/Codex/work/RDNA2-16GB-Runtime/source/main/vendor/nlohmann/json.hpp";
        candidate c;c.name="synthetic_planner";c.capability="workspace_write";
        c.source=R"EXT(#include <nlohmann/json.hpp>
#include <cstring>
#include <string>
extern "C" __declspec(dllexport) int rdna2_ext_entry(const char * input,char * out,size_t cap) {
 auto j=nlohmann::json::parse(input);std::string s;
 if(j.contains("duplicate"))s=R"({"tool":"WorkspaceEdit","tool":"Other","arguments":{}})";
 else s=nlohmann::json{{"tool","WorkspaceEdit"},{"arguments",j}}.dump();
 if(s.size()+1>cap)return 1;std::memcpy(out,s.c_str(),s.size()+1);return 0;
})EXT";
        auto sha=[](const std::string & s){return hash_sha256_hex(s.data(),s.size());};
        c.source_sha256=sha(c.source);c.content_sha256=sha(c.source+c.capability);c.fixtures_sha256=sha("synthetic_fixture");
        replay_fixture f;f.args={{"path","never-created.txt"},{"content","historical"}};
        f.expected_result={{"ok",true},{"historical_result","exact archived bytes"}};
        f.provenance={{"schema","tool_evolution_fixture_v1"},{"original_tool","WorkspaceEdit"},{"capability","workspace_write"},{"source_kind","runtime_executed_tool_v1"}};
        c.fixtures={f};execution_result replay;json promotion,invocation,actual_invocation;std::string error;
        auto rejects_match=[&](const json & plan){try{server_tool_plan::match(plan,f.args,f.provenance);return false;}catch(...){return true;}};
        check(rejects_match({{"tool","Other"},{"arguments",f.args}}),"exact target match");
        check(rejects_match({{"tool","WorkspaceEdit"},{"arguments",json{{"path","other.txt"},{"content","historical"}}}}),"exact arguments match");
        auto numeric=f;numeric.args={{"value",1}};
        bool numeric_rejected=false;try{server_tool_plan::match({{"tool","WorkspaceEdit"},{"arguments",json{{"value",1.0}}}},numeric.args,numeric.provenance);}catch(...){numeric_rejected=true;}
        check(numeric_rejected,"numeric representation must match");
        {
            server_tool_artifacts::manager manager(o);
            check(manager.replay(c,f,replay,error),error);
            check(replay.result==f.expected_result,"archived result");
            check(manager.verify_replay(c,f,replay,error),error);
            check(replay.receipt.at("plan_sha256")==sha(replay.receipt.at("plan").dump()),"plan digest");
            check(replay.receipt.at("isolation").at("capability_count")==0 && replay.receipt.at("isolation").at("lpac")==true && replay.receipt.at("isolation").at("writable_paths").empty(),"capability free LPAC");
            auto mismatch=f;mismatch.provenance["original_tool"]="Other";execution_result refused;
            check(!manager.replay(c,mismatch,refused,error),"tool mismatch accepted");
            mismatch=f;mismatch.args["duplicate"]=true;
            check(!manager.replay(c,mismatch,refused,error),"raw duplicate accepted");
            mismatch=f;mismatch.provenance["capability"]="process_exec";
            check(!manager.replay(c,mismatch,refused,error),"capability mismatch accepted");
            auto tampered=replay;tampered.receipt["plan"]["tool"]="Other";
            check(!manager.verify_replay(c,f,tampered,error),"plan tamper accepted");
            tampered=replay;tampered.result={{"ok",false}};
            check(!manager.verify_replay(c,f,tampered,error),"result tamper accepted");
            auto unsupported=c;unsupported.capability="network_external";
            check(!manager.prepare(unsupported,error),"unsupported accepted");
            unsupported=c;unsupported.capability.clear();check(!manager.prepare(unsupported,error),"undeclared accepted");
            c.replay_receipts={replay.receipt};c.review_receipt={{"synthetic_trusted_review",true}};
            check(manager.register_artifact(c,promotion,error),error);
            check(manager.verify_promotion(c,promotion,error),error);
        }
        c.state=candidate_state::promoted;c.promotion_receipt=promotion;
        {
            server_tool_artifacts::manager manager(o);
            check(manager.verify_replay(c,f,replay,error),error);
            json execution_receipt;
            check(manager.invoke(c,f.args,invocation,error,&execution_receipt),error);
            check(invocation==replay.receipt.at("plan"),"invocation must return plan");
            check(execution_receipt.at("plan_sha256")==sha(invocation.dump()) && execution_receipt.at("input_sha256")==sha(f.args.dump()) &&
                execution_receipt.at("isolation").at("capability_count")==0 && execution_receipt.at("capability")==c.capability,"actual invocation proof");
            actual_invocation=execution_receipt;
            check(!manager.invoke(c,{{"duplicate",true}},invocation,error),"promoted duplicate accepted");
            auto changed=c;changed.capability="read_only";
            check(!manager.invoke(changed,f.args,invocation,error),"planner downgraded to direct result");
            changed=c;changed.capability="process_exec";
            check(!manager.invoke(changed,f.args,invocation,error),"promoted capability tamper");
            json direct;check(manager.run_direct("legacy_readonly",R"( #include <cstring>
extern "C" __declspec(dllexport) int rdna2_ext_entry(const char*,char* out,size_t cap){const char* s="{\"direct\":true}";if(cap<16)return 1;std::memcpy(out,s,16);return 0;})",{},direct,error),error);
            check(direct==json{{"direct",true}},"read_only ABI");
        }
        check(!std::filesystem::exists(std::filesystem::path(argv[1])/"never-created.txt"),"replay dispatched mutation");
        std::cout<<json{{"ok",true},{"checks",checks},{"replay",replay.receipt},{"promotion",promotion},{"actual_invocation",actual_invocation},{"archived_result",replay.result},{"side_effect_dispatches",0}}.dump()<<std::endl;
    } catch(const std::exception & ex) {std::cerr<<"after "<<checks<<" checks: "<<ex.what()<<std::endl;return 1;}
    return 0;
}
