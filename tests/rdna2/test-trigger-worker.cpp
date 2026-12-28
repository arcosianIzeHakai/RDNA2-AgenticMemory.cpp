#include "server-trigger-worker.h"
#include "server-skill-storage.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <thread>
#include <atomic>
#include <cstdlib>
using namespace server_trigger_worker;
namespace fs=std::filesystem;
static int checks=0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__)+": " #x); } while(false)
static job task(const std::string & id) {
    job j; j.mission_id=id; j.dispatch_id="dispatch-"+id; j.goal="Read the exact scoped fact";
    j.role="engineer"; j.allowed_tools={"read_fact"}; j.max_steps=3; return j;
}
static inference_result final(const json &,const execution_context &) { return {"{\"final\":\"done\"}",1}; }
int main(int argc,char **argv) {
    try {
        const fs::path root=argc>=2 ? fs::absolute(fs::u8path(argv[1])) :
            fs::path("D:/Codex/work/rdna2-trigger-worker-tests")/
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        fs::create_directories(root); worker w((root/"state").u8string());
        if (argc>2 && std::string(argv[2])=="--crash") {
            auto infer=[](const json &,const execution_context &) -> inference_result {
                return {"{\"tool\":\"read_fact\",\"arguments\":{}}",1};
            };
            w.run(task("crash"),infer,[&](const std::string &,const json &,const execution_context &) -> json {
                std::ofstream f(root/"side-effect.txt",std::ios::app|std::ios::binary); f << "once\n"; f.close();
                std::_Exit(73);
            });
            return 99;
        }
        CHECK(!fs::exists(root/"fact.txt"));
        { std::ofstream f(root/"fact.txt",std::ios::binary); f << "fact=948271; caveat=exact only\n"; }
        int generations=0,tools=0;
        auto infer=[&](const json & transcript,const execution_context & context) -> inference_result {
            CHECK(!context.stopped()); CHECK(context.remaining_tokens>0);
            CHECK(transcript["job"]["payload"]==json({{"event","file changed"}}));
            if (++generations==1) return {"{\"tool\":\"read_fact\",\"arguments\":{\"path\":\"fact.txt\"}}",7};
            CHECK(transcript["events"].size()==2);
            const auto fact=transcript["events"][1]["output"]["text"].get<std::string>();
            CHECK(fact=="fact=948271; caveat=exact only\n");
            return {json({{"final",fact}}).dump(),9};
        };
        auto tool=[&](const std::string & name,const json & args,const execution_context & context) -> json {
            ++tools; CHECK(name=="read_fact"); CHECK(!context.stopped());
            // Actual scoped callback: only one admitted path, exact file read.
            CHECK(args==json({{"path","fact.txt"}}));
            return {{"ok",true},{"text",server_skill_storage::read(root/"fact.txt",1024)}};
        };
        auto j=task("actual"); j.payload={{"event","file changed"}};
        auto r=w.run(j,infer,tool); CHECK(r.succeeded()); CHECK(generations==2); CHECK(tools==1);
        CHECK(r.final=="fact=948271; caveat=exact only\n"); CHECK(r.evidence["tokens_used"]==16);
        CHECK(r.evidence["events"].size()==6);
        CHECK(r.evidence["goal_verified"]==false);
        worker reopened((root/"state").u8string());
        auto replay=reopened.run(j,infer,tool); CHECK(replay.succeeded()); CHECK(replay.replayed);
        CHECK(replay.evidence==r.evidence); CHECK(generations==2); CHECK(tools==1);
        j.payload["event"]="changed identity";
        CHECK(w.run(j,infer,tool).state=="uncertain"); CHECK(tools==1);

        auto run_output=[&](const std::string & id,const std::string & output,int64_t tokens=1) {
            return w.run(task(id),[&](const json &,const execution_context &) -> inference_result { return {output,tokens}; },tool);
        };
        CHECK(run_output("invalid","not JSON").state=="failed");
        CHECK(run_output("empty","{\"final\":\"\"}").state=="failed");
        CHECK(run_output("mixed","{\"final\":\"done\",\"tool\":\"read_fact\"}").state=="failed");
        CHECK(run_output("not_object","[]").state=="failed");
        CHECK(run_output("duplicate","{\"final\":\"one\",\"final\":\"two\"}").state=="failed");
        CHECK(run_output("whitespace","{\"final\":\"   \"}").state=="failed");
        CHECK(run_output("nested_duplicate","{\"tool\":\"read_fact\",\"arguments\":{\"x\":1,\"x\":2}}").state=="failed");
        CHECK(run_output("denied","{\"tool\":\"delete\",\"arguments\":{}}").state=="failed");
        CHECK(run_output("args","{\"tool\":\"read_fact\",\"arguments\":[]}").state=="failed");
        CHECK(run_output("tokens","{\"final\":\"done\"}",2049).state=="bounded");
        CHECK(run_output("negative","{\"final\":\"done\"}",-1).state=="bounded");
        CHECK(run_output("oversized",std::string(65537,'x')).state=="bounded"); CHECK(tools==1);
        CHECK(w.run(task("backend_missing"),{},tool).state=="failed");
        CHECK(w.run(task("precancel"),final,tool,[]{return true;}).state=="cancelled");
        bool cancel=false;
        r=w.run(task("cancel_before_tool"),[&](const json &,const execution_context &) -> inference_result {
            cancel=true; return {"{\"tool\":\"read_fact\",\"arguments\":{}}",1};
        },tool,[&]{return cancel;});
        CHECK(r.state=="cancelled"); CHECK(tools==1);
        auto shortjob=task("wall"); shortjob.max_wall_ms=1;
        r=w.run(shortjob,[](const json &,const execution_context &) -> inference_result {
            std::this_thread::sleep_for(std::chrono::milliseconds(5)); return {"{\"final\":\"late\"}",1};
        },tool); CHECK(r.state=="bounded");
        auto request=[](const json &,const execution_context &) -> inference_result {
            return {"{\"tool\":\"read_fact\",\"arguments\":{}}",1};
        };
        j=task("step"); j.max_steps=1;
        CHECK(w.run(j,request,tool).state=="bounded"); CHECK(tools==1);
        j=task("budget_before_tool"); j.max_tokens=1;
        CHECK(w.run(j,request,tool).state=="bounded"); CHECK(tools==1);
        CHECK(w.run(task("missing_broker"),request,{}).state=="failed");
        r=w.run(task("tool_failed"),request,[](const std::string &,const json &,const execution_context &) -> json {
            return {{"ok",false},{"error","actual scoped denial"},{"detail",json::array({1,2,3})}};
        });
        CHECK(r.state=="failed");
        CHECK(r.evidence["events"].back()["output"]==json({{"ok",false},{"error","actual scoped denial"},{"detail",json::array({1,2,3})}}));
        CHECK(w.run(task("tool_malformed"),request,[](const std::string &,const json &,const execution_context &) -> json {
            return {{"result","unverifiable"}};
        }).state=="failed");
        CHECK(w.run(task("tool_bad_ok"),request,[](const std::string &,const json &,const execution_context &) -> json {
            return {{"ok","yes"}};
        }).state=="failed");
        j=task("max64"); j.max_steps=64; CHECK(w.run(j,final,tool).succeeded());
        auto mismatch=j; mismatch.workspace="other";
        CHECK(w.run(mismatch,final,tool).state=="uncertain");
        mismatch=j; mismatch.created_ms=1; CHECK(w.run(mismatch,final,tool).state=="uncertain");
        CHECK(w.run(task("model_throw"),[](const json &,const execution_context &) -> inference_result {
            throw std::runtime_error("actual model error");
        },tool).state=="failed");
        CHECK(w.run(task("tool_throw"),request,[](const std::string &,const json &,const execution_context &) -> json {
            throw std::runtime_error("actual broker error");
        }).state=="failed");
        int loopcalls=0;
        r=w.run(task("loop"),request,[&](const std::string &,const json &,const execution_context &) -> json { ++loopcalls; return {{"ok",true}}; });
        CHECK(r.state=="bounded"); CHECK(loopcalls==2);
        // fix17-review item 6: over-budget estimate is recorded UNCAPPED
        // in tokens_used with an explicit reason (never clamped).
        r=w.run(task("overbudget"),[](const json &,const execution_context &) -> inference_result {
            return {"{\"final\":\"done\"}",3000};
        },tool);
        CHECK(r.state=="bounded"); CHECK(r.evidence["tokens_used"]==3000);
        CHECK(r.reason.find("uncapped")!=std::string::npos);
        // fix17-review item 6: evidence overflow windows the transcript
        // (omission marker + cumulative count in the receipt) and the run
        // CONTINUES to completion instead of terminating bounded.
        {
            auto bigjob=task("windowed"); bigjob.max_steps=20; bigjob.max_tokens=100000;
            int calls=0; bool saw_marker=false;
            auto bigtool=[](const std::string &,const json &,const execution_context &) -> json {
                return {{"ok",true},{"text",std::string(60000,'y')}};
            };
            r=w.run(bigjob,[&](const json & transcript,const execution_context &) -> inference_result {
                ++calls;
                for (const auto & e : transcript["events"])
                    if (e.value("kind","")=="transcript_windowed") saw_marker=true;
                if (calls<=8) return {"{\"tool\":\"read_fact\",\"arguments\":{}}",1};
                return {"{\"final\":\"windowed done\"}",1};
            },bigtool);
            CHECK(r.succeeded()); CHECK(saw_marker);
            CHECK(r.evidence.value("transcript_omitted_events",size_t(0))>0);
        }
        std::atomic<bool> entered{false},release{false}; result threaded;
        std::thread owner([&] {
            threaded=w.run(task("busy"),[&](const json &,const execution_context &) -> inference_result {
                entered=true; while(!release) std::this_thread::yield(); return {"{\"final\":\"done\"}",1};
            },tool);
        });
        while(!entered) std::this_thread::yield();
        auto busy=reopened.run(task("busy"),final,tool); release=true; owner.join();
        CHECK(busy.state=="uncertain"); CHECK(threaded.succeeded());
        // Real process terminates after side effect and before durable result.
        auto command="\""+std::string(argv[0])+"\" \""+root.u8string()+"\" --crash";
#ifdef _WIN32
        command="\""+command+"\"";
#endif
        const int child=std::system(command.c_str()); CHECK(child!=0);
        int retried=0;
        r=reopened.run(task("crash"),[&](const json &,const execution_context &) -> inference_result {++retried;return {};},
            [&](const std::string &,const json &,const execution_context &) -> json {++retried;return {};});
        CHECK(r.state=="uncertain"); CHECK(r.replayed); CHECK(retried==0);
        CHECK(server_skill_storage::read(root/"side-effect.txt",1024)=="once\n");
        const auto corrupt=root/"state"/server_skill_storage::sha256("actual")/"receipt.json";
        server_skill_storage::write_new(root/"successful-file-callback-receipt.json",
            server_skill_storage::read(corrupt,4*1024*1024));
        { std::ofstream f(corrupt,std::ios::binary); f << "{}"; }
        CHECK(w.run(task("actual"),final,tool).state=="uncertain"); CHECK(tools==1);
        std::cout << "PASS " << checks << " checks; actual file callback, durable replay and process crash refusal\n";
        return 0;
    } catch (const std::exception & e) { std::cerr << "FAIL " << e.what() << '\n'; return 1; }
}
