// CPU-only policy admission test. Includes the isolated candidate header directly.
// Synthetic 24-byte GGUF headers and module byte files exercise configure(),
// not model loading, serializer compatibility, inference, or a GPU backend.
#include "server-auto-ssd.h"
#include <algorithm>
#include <iostream>
#include <vector>
using namespace server_auto_ssd;
static int checks=0;
#define CHECK(x) do{++checks;if(!(x))throw std::runtime_error("failed: " #x);}while(false)
static void write_bytes(const fs::path&p,const std::string&s){std::ofstream f(p,std::ios::binary);f<<s;if(!f)throw std::runtime_error("fixture write failed");}
static void write_json(const fs::path&p,const json&j){write_bytes(p,j.dump());}
int main(int argc,char**argv){try{
 if(argc!=2)throw std::runtime_error("expected writable fixture directory");
 const fs::path base=fs::u8path(argv[1]);fs::create_directories(base);CHECK(fs::u8path(canonical(base.u8string())).is_absolute());
 const auto dir=base/"cache";fs::create_directories(dir);
 const std::vector<std::string> names={"glm-4-9b-chat-1m-Q4_K_M.gguf","glm-4-9b-chat-1m.i1-Q4_K_S.gguf","Huihui-Qwythos-9B-Claude-Mythos-5-1M-abliterated-Q4_K.gguf","PINQWEN-3.5-9B-1M-BF16.i1-Q4_K_S.gguf","Qwen2.5-7B-Instruct-1M-Q4_K_S.gguf","Qwythos-9B-Claude-Mythos-5-1M-heretic-abliterated.i1-Q4_K_S.gguf","Qwythos-9B-Claude-Mythos-5-1M-Q4_K_M.gguf"};
 json modules=json::array();
 // The identity must describe the runtime actually executing, so the fixture
 // pins every module this process has loaded (plus packaged modules that a
 // server build may load) instead of a stale hard-coded list.
 std::vector<std::string> module_names=loaded_runtime_modules();
 for(const char*n:{"llama-server-impl.dll","ggml-hip.dll"})if(std::find(module_names.begin(),module_names.end(),n)==module_names.end())module_names.push_back(n);
 for(const auto &n:module_names){const auto file=base/n;write_bytes(file,"test-only-not-a-module");auto f=facts(file.u8string());f["name"]=n;f["sha256"]=sha_file(file);modules.push_back(f);}
 const json config={{"n_ctx",750000}};
 json root={{"schema",3},{"prefix_mode",prefix_mode},{"cache_dir",canonical(dir.u8string())},{"max_file_bytes",max_file_limit},{"reserve_ram_bytes",ram_reserve},{"max_total_bytes",32ull*1024*1024*1024},{"entries",json::array()}};
 for(size_t i=0;i<names.size();++i){const auto file=base/("model"+std::to_string(i)+".gguf");write_bytes(file,"GGUF"+std::string(20,'x'));auto f=facts(file.u8string());f["header_bytes"]=24;f["header_sha256"]=sha_file(file);json id={{"model_id",names[i]},{"prefix_mode",prefix_mode},{"model",f},{"mmproj",nullptr},{"config",config},{"runtime_files",modules},{"env",json::object()}};root["entries"].push_back({{"model_id",names[i]},{"identity",id},{"fingerprint",digest(id.dump())}});}
 const auto policy_file=base/"policy.json";std::string reason;
 const char*old_disable=std::getenv("MSTY_AUTO_SSD_CACHE_DISABLED");const std::string disabled=old_disable?old_disable:"";_putenv_s("MSTY_AUTO_SSD_CACHE_DISABLED","");
 const auto resolver=[&](const std::string&n){return(base/n).u8string();};
 const auto accept=[&](const json&j,size_t selected){write_json(policy_file,j);const auto&id=root["entries"][selected]["identity"];policy p;const bool ok=p.configure(policy_file.u8string(),id["model"]["path"].get<std::string>(),"",config,json::object(),reason,resolver);if(!ok)std::cerr<<"accept refused selected="<<selected<<" reason="<<reason<<"\n";CHECK(ok==p.enabled);return ok;};
 // Complete original seven and exact retained six must each configure all members.
 for(size_t i=0;i<7;++i)CHECK(accept(root,i));
 auto six=root;six["entries"].erase(six["entries"].begin());for(size_t i=1;i<7;++i)CHECK(accept(six,i));CHECK(!accept(six,0));
 // Every alternative six-model omission must be refused for every selected member.
 for(size_t missing=1;missing<7;++missing){auto j=root;j["entries"].erase(j["entries"].begin()+missing);for(size_t i=0;i<7;++i)CHECK(!accept(j,i));}
 // Set membership, duplicates, casing and container types remain strict.
 for(auto base_policy:{root,six}){
  auto j=base_policy;j["entries"][1]=j["entries"][0];CHECK(!accept(j,1));
  j=base_policy;j["entries"][0]["model_id"]="unapproved.gguf";CHECK(!accept(j,1));
  j=base_policy;j["entries"][0]["model_id"]="GLM-4-9B-CHAT-1M.I1-Q4_K_S.GGUF";CHECK(!accept(j,1));
  j=base_policy;j["entries"][0]["model_id"]=nullptr;CHECK(!accept(j,1));
  j=base_policy;j["entries"][0]["identity"]["model_id"]="wrong-id";CHECK(!accept(j,base_policy["entries"].size()==7?0:1));
 }
 for(size_t count=0;count<=10;++count){if(count==6||count==7)continue;auto j=root;j["entries"]=json::array();for(size_t i=0;i<count;++i)j["entries"].push_back(root["entries"][i%7]);CHECK(!accept(j,1));}
 for(auto entries:{json::object(),json("invalid"),json(nullptr)}){auto j=root;j["entries"]=entries;CHECK(!accept(j,1));}
 // Order does not change exact set admission.
 auto reversed=root;std::reverse(reversed["entries"].begin(),reversed["entries"].end());CHECK(accept(reversed,1));
 auto reversed_six=six;std::reverse(reversed_six["entries"].begin(),reversed_six["entries"].end());CHECK(accept(reversed_six,1));
  // The legacy global-disable variable cannot turn off required SSD caching.
  _putenv_s("MSTY_AUTO_SSD_CACHE_DISABLED","1");CHECK(accept(root,1));CHECK(accept(six,1));_putenv_s("MSTY_AUTO_SSD_CACHE_DISABLED","");
  for(auto base_policy:{root,six}){auto j=base_policy;j["reserve_ram_bytes"]=ram_reserve-1;CHECK(!accept(j,1));j=base_policy;j["reserve_ram_bytes"]=legacy_ram_reserve;CHECK(accept(j,1));j=base_policy;j["reserve_ram_bytes"]=legacy_ram_reserve+1;CHECK(!accept(j,1));j=base_policy;j["schema"]=2;CHECK(!accept(j,1));j=base_policy;j["max_file_bytes"]=max_file_limit+1;CHECK(!accept(j,1));}
 // Schema 4 admits arbitrary stable model IDs with safe path segments only when the complete
 // identity is bound to the exact GGUF path and runtime/config fingerprint.
 auto generic=root;generic["schema"]=policy_schema;generic["entries"]=json::array();
 auto candidate=root["entries"][0];candidate["model_id"]="Mellum2.1-12B-A2.5B-Instruct-Q8_0.gguf";candidate["identity"]["model_id"]=candidate["model_id"];candidate["fingerprint"]=digest(candidate["identity"].dump());generic["entries"].push_back(candidate);
 CHECK(accept(generic,0));CHECK(valid_policy_model_id("Mellum2.1-12B-A2.5B-Instruct-Q8_0.gguf"));
 auto nested=generic;const std::string nested_id="LocalModelExplorer-2026-12-05/01-Mellum-Instruct-Q6_K/Mellum2.1-12B-A2.5B-Instruct-Q6_K.gguf";nested["entries"][0]["model_id"]=nested_id;nested["entries"][0]["identity"]["model_id"]=nested_id;nested["entries"][0]["fingerprint"]=digest(nested["entries"][0]["identity"].dump());CHECK(accept(nested,0));CHECK(valid_policy_model_id(nested_id));
 for(const auto &bad_id:{std::string("../model.gguf"),std::string("/model.gguf"),std::string("sub//model.gguf"),std::string("sub/../model.gguf"),std::string("sub/./model.gguf"),std::string("sub/model.gguf/"),std::string("C:model.gguf"),std::string(""),std::string("bad\nname")}){auto j=generic;j["entries"][0]["model_id"]=bad_id;j["entries"][0]["identity"]["model_id"]=bad_id;j["entries"][0]["fingerprint"]=digest(j["entries"][0]["identity"].dump());CHECK(!accept(j,0));}
 auto many=generic;many["entries"]=json::array();for(size_t i=0;i<max_policy_entries;++i){auto e=candidate;e["model_id"]="model-"+std::to_string(i)+".gguf";e["identity"]["model_id"]=e["model_id"];e["fingerprint"]=digest(e["identity"].dump());many["entries"].push_back(e);}CHECK(accept(many,0));
 auto too_many=many;auto extra=candidate;extra["model_id"]="model-extra.gguf";extra["identity"]["model_id"]=extra["model_id"];extra["fingerprint"]=digest(extra["identity"].dump());too_many["entries"].push_back(extra);CHECK(!accept(too_many,0));
 auto duplicate=generic;duplicate["entries"].push_back(duplicate["entries"][0]);CHECK(!accept(duplicate,0));
 // Schema 4 also auto-admits a newly downloaded GGUF with no saved preset yet, isolating it cleanly.
 const auto unlisted_file=base/"brand-new-download.gguf";write_bytes(unlisted_file,"GGUF"+std::string(20,'y'));
 write_json(policy_file,generic);policy unlisted;CHECK(unlisted.configure(policy_file.u8string(),unlisted_file.u8string(),"",config,json::object(),reason,resolver));CHECK(unlisted.enabled);
 auto empty_generic=generic;empty_generic["entries"]=json::array();
 write_json(policy_file,empty_generic);policy empty_unlisted;CHECK(empty_unlisted.configure(policy_file.u8string(),unlisted_file.u8string(),"",config,json::object(),reason,resolver));CHECK(empty_unlisted.enabled);
 write_json(base/"policy-seven.json",root);write_json(base/"policy-six.json",six);
 _putenv_s("MSTY_AUTO_SSD_CACHE_DISABLED",disabled.c_str());std::cout<<"PASS "<<checks<<" assertions; CPU-only policy admission, no GPU/model/state calls\n";return 0;
}catch(const std::exception&e){std::cerr<<"FAIL: "<<e.what()<<"\n";return 1;}}
