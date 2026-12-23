#include "server-auto-ssd.h"
#include <iostream>
using namespace server_auto_ssd;
static unsigned checked=0;
#define CHECK(x) do { ++checked;if(!(x))throw std::runtime_error("check failed: " #x); }while(false)
static void bytes(const fs::path &p,char c,size_t n){std::ofstream f(p,std::ios::binary|std::ios::trunc);f<<std::string(n,c);if(!f)throw std::runtime_error("fixture write failed");}
int main(int argc,char **argv){
 try{
  if(argc!=3)throw std::runtime_error("expected native policy and isolated scratch directory");
  auto base=fs::u8path(argv[2]);fs::create_directories(base);base=fs::u8path(canonical(base.u8string()));
  auto root=read_json(fs::u8path(argv[1]));root["cache_dir"]=canonical(base.u8string());
  root["max_file_bytes"]=max_file_limit;root["max_model_bytes"]=max_model_limit;
  root["max_total_bytes"]=1; // Legacy shared quota is ignored, not a common gate.
  json modules=json::array();
  for(const auto *name:{"llama-server.exe","llama-server-impl.dll","llama-common.dll","llama.dll","ggml-hip.dll"}){
   const auto file=base/name;bytes(file,'m',16);auto module=facts(file.u8string());module["name"]=name;module["sha256"]=sha_file(file);modules.push_back(module);
  }
  for(auto &entry:root["entries"]){
   const auto id=entry.at("model_id").get<std::string>();const auto model=base/(digest(id)+".gguf");
   {std::ofstream f(model,std::ios::binary);f<<"GGUF"<<std::string(20,'x');}
   auto model_facts=facts(model.u8string());model_facts["header_bytes"]=24;model_facts["header_sha256"]=sha_file(model);
   json identity={{"model_id",id},{"prefix_mode",prefix_mode},{"model",model_facts},{"mmproj",nullptr},{"runtime_files",modules},{"config",json::object()},{"env",json::object()}};
   entry["identity"]=identity;entry["fingerprint"]=digest(identity.dump());entry["max_model_bytes"]=max_model_limit;entry.erase("cache_dir");
  }
  const auto policy_path=base/"policy.json";{std::ofstream f(policy_path);f<<root.dump();}
  auto configured=[&](size_t index){
   const auto &entry=root["entries"].at(index);const auto &identity=entry.at("identity");
   for(const auto &item:identity.at("env").items())_putenv_s(item.key().c_str(),item.value().get<std::string>().c_str());
   _putenv_s("MSTY_AUTO_SSD_CACHE_DISABLED","");
   const auto resolver=[&](const std::string &name){for(const auto &file:identity.at("runtime_files"))if(file.at("name")==name)return file.at("path").get<std::string>();throw std::runtime_error("unregistered module");};
   policy result;std::string reason;const auto mm=identity.at("mmproj").is_null()?std::string():identity.at("mmproj").at("path").get<std::string>();
   const auto projector=mm.empty() ? nullptr : input_generation::prepare(mm);
   if(!result.configure(policy_path.u8string(),identity.at("model").at("path").get<std::string>(),mm,identity.at("config"),json::object(),reason,resolver,{},projector))throw std::runtime_error(reason);
   return result;
  };
  auto a=configured(0),b=configured(1);
  CHECK(a.max_model==80000000000ull);CHECK(b.max_model==80000000000ull);
  CHECK(a.max_file==80000000000ull);CHECK(max_file_limit==80000000000ull);
  CHECK(a.dir==cache_io_path(base/"models"/digest(a.model_id)));CHECK(b.dir==cache_io_path(base/"models"/digest(b.model_id)));CHECK(a.dir!=b.dir);
  bytes(base/"auto-v3-legacy-shared.bin",'l',1000);
  bytes(a.dir/"auto-v3-orphan.bin",'a',4);bytes(b.dir/"auto-v3-orphan.bin",'b',8);
  CHECK(a.budget_model(80000000000ull-4));CHECK(!a.budget_model(80000000000ull-3));
  CHECK(b.budget_model(80000000000ull-8));CHECK(!b.budget_model(80000000000ull-7));
  bytes(b.dir/"auto-v3-orphan.bin",'b',4096);CHECK(a.budget_model(80000000000ull-4));
  const auto tool=digest("same tools");std::string reason;int exports=0;
  const auto first_saved=a.publish(16,digest("a first"),100,tool,[&](const fs::path&p){++exports;bytes(p,'x',16);return size_t(16);},reason);
  if(!first_saved)std::cerr<<"A_PUBLISH_REASON="<<reason<<"\n";
  CHECK(first_saved);
  CHECK(b.publish(16,digest("b first"),100,tool,[&](const fs::path&p){++exports;bytes(p,'y',16);return size_t(16);},reason));
  const auto original=read_json(a.manifest);const auto payload=a.state;const auto original_hash=sha_file(payload);
  a.max_model=4;a.state.clear();const auto before=exports;
  CHECK(!a.publish(1,digest("a refused"),101,tool,[&](const fs::path&p){++exports;bytes(p,'z',1);return size_t(1);},reason));
  CHECK(exports==before);CHECK(reason=="per-model cache budget refused");CHECK(read_json(a.manifest)==original);CHECK(sha_file(payload)==original_hash);
  CHECK(b.budget_model(80000000000ull-4096)); // Model A's allowance cannot charge B.
  CHECK(!disk_admit(80000000000ull,disk_reserve+disk_commit_margin+80000000000ull-1));
  CHECK(disk_admit(80000000000ull,disk_reserve+disk_commit_margin+80000000000ull));
  CHECK(!disk_admit(1,disk_reserve));CHECK(disk_reserve==20000000000ull);
  CHECK(process_ram_limit==10000000000ull);CHECK(ram_reserve==512ull*1024*1024);
  std::cout<<checked<<" per-model quota checks passed; 80GB boundaries use arithmetic, small fixtures only, no model/server loads\n";
  return 0;
 }catch(const std::exception&e){std::cerr<<"FAIL after "<<checked<<": "<<e.what()<<"\n";return 1;}
}
