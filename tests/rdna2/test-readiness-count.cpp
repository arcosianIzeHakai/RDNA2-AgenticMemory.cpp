#include "server-auto-ssd-readiness.h"
#include <iostream>
using namespace server_auto_ssd_readiness;
static int checks=0;
#define CHECK(x) do {++checks;if(!(x))throw std::runtime_error("check failed: " #x);}while(false)
int main(int argc,char **argv) {
 try {
    if(argc!=2)throw std::runtime_error("synthetic policy fixture path required");
    const auto policy=server_auto_ssd::read_json(std::filesystem::u8path(argv[1]));
    for(const auto & entry:policy.at("entries"))CHECK(policy_admits(policy,entry.at("model_id").get<std::string>()));
    CHECK(!policy_admits(policy,"not-approved.gguf"));
    auto bad=policy;bad["schema"]=2;CHECK(!policy_admits(bad,policy.at("entries")[0].at("model_id")));
    bad=policy;bad["entries"][1]=bad["entries"][0];CHECK(!policy_admits(bad,policy.at("entries")[0].at("model_id")));
    const auto removed_id=policy.at("entries")[1].at("model_id").get<std::string>();
    bad=policy;bad["entries"].erase(1);
    CHECK(policy_admits(bad,policy.at("entries")[0].at("model_id").get<std::string>()));
    CHECK(!policy_admits(bad,removed_id));
    auto partial=policy;partial["entries"].erase(partial["entries"].begin());
    for(const auto&e:partial["entries"])CHECK(policy_admits(partial,e.at("model_id").get<std::string>()));
    CHECK(!policy_admits(partial,policy.at("entries")[0].at("model_id").get<std::string>()));
    auto empty=policy;empty["entries"]=server_auto_ssd::json::array();CHECK(!policy_admits(empty,policy["entries"][0]["model_id"]));
    auto too_many=policy;
    while(too_many["entries"].size()<=server_auto_ssd::max_policy_entries){
        auto entry=policy["entries"][0];const auto id="readiness-extra-"+std::to_string(too_many["entries"].size())+".gguf";
        entry["model_id"]=id;entry["identity"]["model_id"]=id;entry["fingerprint"]=server_auto_ssd::digest(entry["identity"].dump());too_many["entries"].push_back(entry);
    }
    CHECK(!policy_admits(too_many,too_many["entries"][0]["model_id"]));
    auto unknown=partial;unknown["entries"][0]["model_id"]="unknown.gguf";CHECK(!policy_admits(unknown,partial["entries"][1]["model_id"]));
    auto duplicate=partial;duplicate["entries"][1]=duplicate["entries"][0];CHECK(!policy_admits(duplicate,duplicate["entries"][0]["model_id"]));
    auto object_entries=policy;object_entries["entries"]=server_auto_ssd::json::object();CHECK(!policy_admits(object_entries,policy["entries"][1]["model_id"]));
    for(const char * path:{"/completion","/completions","/v1/completions","/chat/completions","/v1/chat/completions"})CHECK(completion_path(path));
    for(const char * path:{"/embeddings","/v1/embeddings","/props","/models/load","/slots","/v1/chat/completions/other"})CHECK(!completion_path(path));
    _putenv_s("MSTY_AUTO_SSD_CACHE_POLICY",argv[1]);_putenv_s("MSTY_AUTO_SSD_CACHE_DISABLED","");
    const std::string name=policy.at("entries")[0].at("model_id");
     CHECK(enabled_for(name));_putenv_s("MSTY_AUTO_SSD_CACHE_DISABLED","1");CHECK(enabled_for(name));
    _putenv_s("MSTY_AUTO_SSD_CACHE_DISABLED","");_putenv_s("MSTY_AUTO_SSD_CACHE_POLICY","");CHECK(!enabled_for(name));
    auto generic=policy;generic["schema"]=server_auto_ssd::policy_schema;generic["entries"]=server_auto_ssd::json::array();
    auto mellum=policy.at("entries")[0];mellum["model_id"]="Mellum2.1-12B-A2.5B-Instruct-Q8_0.gguf";mellum["identity"]["model_id"]=mellum["model_id"];mellum["fingerprint"]=server_auto_ssd::digest(mellum["identity"].dump());generic["entries"].push_back(mellum);
    CHECK(policy_admits(generic,"Mellum2.1-12B-A2.5B-Instruct-Q8_0.gguf"));CHECK(!policy_admits(generic,"not-approved.gguf"));
    registry state;int64_t now=100;int sleeps=0;
    auto clock=[&](){return now;};auto sleep=[&](int64_t ms){CHECK(ms>0 && ms<=25);now+=ms;++sleeps;};
    state.loaded(name,1234,now);const auto cold=state.get(name,1234);CHECK(cold.deadline==2100 && cold.generation!=0);
    auto available=[&](){return state.current(name,cold);};
    CHECK(wait_until(cold,clock,sleep,[](){return false;},available)==outcome::ready);
    CHECK(now==2100 && sleeps==80);
    sleeps=0;CHECK(wait_until(cold,clock,sleep,[](){return false;},available)==outcome::ready);CHECK(sleeps==0);
    state.loaded(name,1234,now);auto next=state.get(name,1234);CHECK(next.generation!=cold.generation);
    now+=1000;const auto overlap=state.fallback(name,1234,now);CHECK(overlap.deadline==next.deadline && overlap.generation==next.generation);
    sleeps=0;CHECK(wait_until(overlap,clock,sleep,[](){return false;},[&](){return state.current(name,overlap);})==outcome::ready);CHECK(sleeps==40);
    state.loaded(name,1234,now);const auto cancel=state.get(name,1234);const auto cancel_at=now+775;
    CHECK(wait_until(cancel,clock,sleep,[&](){return now>=cancel_at;},[](){return true;})==outcome::cancelled);CHECK(now==cancel_at);
    state.loaded(name,1234,now);const auto stopped=state.get(name,1234);const auto stop_at=now+500;
    CHECK(wait_until(stopped,clock,sleep,[](){return false;},[&](){return now<stop_at;})==outcome::unavailable);CHECK(now==stop_at);
    state.unloaded(name);CHECK(!state.current(name,stopped));CHECK(state.get(name,1234).generation==0);
    state.loaded(name,1234,now);const auto reused_port=state.get(name,1234);CHECK(reused_port.generation!=stopped.generation);
    state.loaded(name,5678,now);CHECK(!state.current(name,reused_port));CHECK(state.get(name,1234).generation==0);
    const auto fallback=state.fallback(name,9012,now);CHECK(fallback.port==9012 && fallback.deadline==now+2000);
    const auto repeated=state.fallback(name,9012,now+1000);CHECK(repeated.generation==fallback.generation && repeated.deadline==fallback.deadline);
    // Callback reacquires registry mutex: no readiness mutex can be held by wait.
    now=fallback.deadline-25;CHECK(wait_until(fallback,clock,sleep,[](){return false;},[&](){return state.current(name,fallback);})==outcome::ready);
    CHECK(server_auto_ssd::ram_reserve==512ull*1024*1024);
    CHECK(server_auto_ssd::admit(1024*1024,2304ull*1024*1024));
    constexpr uint64_t opt_in_ceiling=14000000000ull;
    CHECK(server_auto_ssd::admit(1024*1024,0,UINT64_MAX));
    CHECK(server_auto_ssd::admit(1024*1024,server_auto_ssd::ram_reserve+server_auto_ssd::stream_workspace,0,opt_in_ceiling,server_auto_ssd::ram_reserve));
    CHECK(!server_auto_ssd::admit(1024*1024,server_auto_ssd::ram_reserve+server_auto_ssd::stream_workspace-1,0,opt_in_ceiling,server_auto_ssd::ram_reserve));
    constexpr uint64_t payload=512ull*1024*1024;
    const auto before=server_auto_ssd::ram_reserve+server_auto_ssd::stream_workspace;
    CHECK(server_auto_ssd::admit(payload,before,0,opt_in_ceiling,server_auto_ssd::ram_reserve));
    CHECK(!server_auto_ssd::admit(payload,before-server_auto_ssd::stream_workspace,0,opt_in_ceiling,server_auto_ssd::ram_reserve));
    CHECK(server_auto_ssd::post_save_admit(before-server_auto_ssd::stream_workspace,0,opt_in_ceiling,server_auto_ssd::ram_reserve));
    CHECK(!server_auto_ssd::post_save_admit(server_auto_ssd::ram_reserve-1,0,opt_in_ceiling,server_auto_ssd::ram_reserve));
    CHECK(server_auto_ssd::saved_size_matches(payload,payload,payload+8));
    CHECK(!server_auto_ssd::saved_size_matches(payload-1,payload,payload+8));
    CHECK(!server_auto_ssd::saved_size_matches(payload,payload,payload-1));
    CHECK(!server_auto_ssd::saved_size_matches(server_auto_ssd::max_file_limit+1,server_auto_ssd::max_file_limit+1,server_auto_ssd::max_file_limit+1));
    std::cout<<"READINESS_ASSERTIONS_PASSED="<<checks<<"\n";
    return 0;
 }catch(const std::exception & e){std::cerr<<e.what()<<"\n";return 1;}
}
