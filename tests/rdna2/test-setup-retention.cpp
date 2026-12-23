#include "../../tools/server/server-auto-ssd.h"
#include <iostream>
using namespace server_auto_ssd;
static unsigned checked=0;
#define CHECK(x) do { ++checked;if(!(x))throw std::runtime_error("check failed: " #x); }while(false)
static void bytes(const fs::path &p,char value,size_t count) { std::ofstream f(p,std::ios::binary|std::ios::trunc);f<<std::string(count,value);if(!f)throw std::runtime_error("fixture write failed"); }
int main(int argc,char **argv) {
 try {
  if(argc!=2)throw std::runtime_error("expected isolated scratch directory");
  fs::create_directories(fs::u8path(argv[1]));
  policy cache;cache.enabled=true;cache.dir=fs::u8path(canonical(argv[1]));cache.model_id="glm-4-9b-chat-1m.i1-Q4_K_S.gguf";cache.fingerprint=std::string(64,'f');cache.max_model=max_model_limit;cache.select_kind("setup");
  const auto tools=digest("full tools"),auxiliary_tools=digest("[]");std::string reason;int saved=0;
  const bool initial=cache.publish(128,digest("full setup"),36604,tools,[&](const fs::path&p){++saved;bytes(p,'a',128);return size_t(128);},reason);
  if(!initial)throw std::runtime_error("initial fixture save refused: "+reason);
  CHECK(initial);
  const auto original=read_json(cache.manifest);const auto state=cache.state;const auto payload_hash=sha_file(state);
  CHECK(original.at("tokens")==36604);
  // Simulate a stale per-request policy object: retention must consult disk.
  cache.state.clear();
  CHECK(!cache.publish(16,digest("title"),4,auxiliary_tools,[&](const fs::path&p){++saved;bytes(p,'b',16);return size_t(16);},reason));
  CHECK(saved==1);CHECK(reason.find("retained larger complete setup")!=std::string::npos);
  CHECK(read_json(cache.manifest)==original);CHECK(fs::exists(state));CHECK(sha_file(state)==payload_hash);
  CHECK(!fs::exists(cache.dir/"auto-v3.pending.bin"));CHECK(!fs::exists(cache.dir/"auto-v3.pending.json"));
  json verified;CHECK(cache.cached_metadata(verified,reason));CHECK(verified.at("tokens")==36604);
  // Real edits using the same tool schema can replace their own setup.
  CHECK(cache.publish(64,digest("edited setup"),35000,tools,[&](const fs::path&p){++saved;bytes(p,'c',64);return size_t(64);},reason));
  CHECK(saved==2);CHECK(read_json(cache.manifest).at("tokens")==35000);CHECK(!fs::exists(state));
  // A new larger full setup can update even when its tool schema has changed.
  CHECK(cache.publish(96,digest("expanded setup"),37000,digest("expanded tools"),[&](const fs::path&p){++saved;bytes(p,'d',96);return size_t(96);},reason));
  CHECK(read_json(cache.manifest).at("tokens")==37000);
  // A corrupt payload must not prevent replacement with a valid generation.
  bytes(cache.state,'x',96);
  CHECK(cache.publish(16,digest("new setup"),10,auxiliary_tools,[&](const fs::path&p){++saved;bytes(p,'e',16);return size_t(16);},reason));
  CHECK(read_json(cache.manifest).at("tokens")==10);
  std::cout<<checked<<" setup-retention checks passed; no model or server loaded\n";
  return 0;
 }catch(const std::exception&e){std::cerr<<"FAIL after "<<checked<<": "<<e.what()<<"\n";return 1;}
}
