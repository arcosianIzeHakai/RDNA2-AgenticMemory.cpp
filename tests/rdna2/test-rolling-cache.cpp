#include "server-auto-ssd.h"
#include <iostream>
using namespace server_auto_ssd;
static unsigned checked=0;
#define CHECK(x) do { ++checked;if(!(x))throw std::runtime_error("check failed: " #x); }while(false)
static void bytes(const fs::path &p,char value,size_t count) {
 std::ofstream stream(p,std::ios::binary|std::ios::trunc);
 stream<<std::string(count,value);
 if(!stream)throw std::runtime_error("fixture write failed");
}
int main(int argc,char **argv) {
 try {
  if(argc!=2)throw std::runtime_error("expected isolated D: scratch directory");
  fs::create_directories(fs::u8path(argv[1]));
  const json first={{"role","user"},{"content","Read first nonce fixture for chat A"}};
  json a={{"messages",json::array({json{{"role","system"},{"content","Persona, nine skills and tools"}},first})}};
  CHECK(rolling_kind(a).empty()); // no stable identity, despite being the first user request
  CHECK(rolling_kind(a,"stable-chat-A")=="rolling_"+digest("chat-id:stable-chat-A")); // stable identity enables first-turn capture
  a["messages"].push_back({{"role","assistant"},{"tool_calls",json::array({json{{"id","read-a"},{"type","function"}}})}});
  a["messages"].push_back({{"role","tool"},{"tool_call_id","read-a"},{"content","NONCE_A"}});
  const auto kind_a=rolling_kind(a);
  CHECK(kind_a.empty()); // no stable chat identity: do not key rolling state by prompt text
  const auto stable_kind_a=rolling_kind(a,"stable-chat-A");
  CHECK(allowed_kind(stable_kind_a));CHECK(stable_kind_a.size()==72);CHECK(stable_kind_a.rfind("rolling_",0)==0);
  auto longer=a;longer["messages"].push_back({{"role","assistant"},{"content","Read verified NONCE_A"}});
  longer["messages"].push_back({{"role","user"},{"content","Continue this chat"}});
  CHECK(rolling_kind(longer).empty());
  CHECK(rolling_kind(longer,"stable-chat-A")==stable_kind_a);
  auto b=a;b["messages"][1]["content"]="Different first nonce fixture for chat B";
  CHECK(rolling_kind(b).empty());
  const auto kind_b=rolling_kind(b,"stable-chat-B");CHECK(kind_b!=stable_kind_a);CHECK(allowed_kind(kind_b));
  auto edited=a;edited["messages"][3]["content"]="CHANGED_TOOL_RESULT";
  CHECK(rolling_kind(edited,"stable-chat-A")==stable_kind_a); // namespace only; causal validation is separate
  CHECK(exact_prefix(30501,30500,30500));
  CHECK(!exact_prefix(30501,30500,30499)); // late changed tool result cannot restore the full old state
  CHECK(safe_lcp_keep(30499,30501,32,true)==30496); // dense causal LCP only
  CHECK(safe_lcp_keep(30499,30501,32,false)==0); // hybrid/recurrent never trims old full state
  CHECK(should_split(true,30500,30500));CHECK(!should_split(true,30499,30500));
  CHECK(!should_split(true,30501,30500)); // actual task.size()-1 boundary only
  json title={{"messages",json::array({json{{"role","system"},{"content","Generate a chat title"}},json{{"role","user"},{"content","Hello"}}})}};
  CHECK(rolling_kind(title).empty());
  auto explicit_a=a;explicit_a["metadata"]={{"cache_chat_id","stable-chat-A"}};
  auto explicit_b=b;explicit_b["metadata"]={{"cache_chat_id","stable-chat-A"}};
  CHECK(rolling_kind(explicit_a)==rolling_kind(explicit_b));
  explicit_b["metadata"]["cache_chat_id"]="stable-chat-B";
  CHECK(rolling_kind(explicit_a)!=rolling_kind(explicit_b));
  auto invalid=a;invalid["metadata"]={{"cache_chat_id",std::string(1025,'x')}};
  CHECK(rolling_kind(invalid).empty()); // unbounded client namespace refused
  CHECK(!allowed_kind("rolling_"));CHECK(!allowed_kind("rolling_../setup"));
  CHECK(!allowed_kind("rolling_"+std::string(64,'z')));CHECK(!allowed_kind("rolling_"+std::string(65,'a')));
  nlohmann::ordered_json ordered=a;CHECK(rolling_kind(ordered).empty());
  auto reordered=ordered;reordered["messages"][1]=nlohmann::ordered_json{{"content",first.at("content")},{"role","user"}};
  CHECK(rolling_kind(reordered).empty());
  CHECK(rolling_kind(a,"stable-header-A")!=rolling_kind(a,"stable-header-B"));
  CHECK(rolling_kind(a,"stable-header-A")==rolling_kind(b,"stable-header-A"));

  policy base;base.enabled=true;base.dir=fs::u8path(canonical(argv[1]));
  base.model_id="Qwythos-9B-Claude-Mythos-5-1M-heretic-abliterated.i1-Q4_K_S.gguf";
  base.fingerprint=std::string(64,'f');base.max_model=max_model_limit;
  const auto tools=digest("the actual full tool schema"),auxiliary=digest("[]");
  int callbacks=0;std::string reason;
  auto save=[&](char value,size_t count){return [&,value,count](const fs::path &p){++callbacks;bytes(p,value,count);return count;};};
  policy setup=base;setup.select_kind("setup");
  CHECK(setup.publish(64,digest("static setup"),30000,tools,save('s',64),reason));
  const auto setup_meta=read_json(setup.manifest);const auto setup_file=setup.state;
  policy ca=base;ca.select_kind(stable_kind_a);
  CHECK(ca.publish(128,digest("chat A current full prefill"),30500,tools,save('a',128),reason));
  const auto a_file=ca.state;const auto a_manifest=ca.manifest;
  CHECK(ca.manifest!=setup.manifest);CHECK(fs::exists(setup_file));CHECK(read_json(setup.manifest)==setup_meta);
  policy cb=base;cb.select_kind(kind_b);
  CHECK(cb.publish(96,digest("chat B current full prefill"),30400,tools,save('b',96),reason));
  const auto b_file=cb.state;const auto b_meta=read_json(cb.manifest);
  CHECK(ca.manifest!=cb.manifest);CHECK(fs::exists(a_file));CHECK(read_json(ca.manifest).at("tokens")==30500);
  json verified;CHECK(ca.cached_metadata(verified,reason));CHECK(verified.at("kind")==stable_kind_a);
  CHECK(cb.cached_metadata(verified,reason));CHECK(verified.at("kind")==kind_b);
  CHECK(ca.publish(160,digest("chat A appended tool result"),31000,tools,save('c',160),reason));
  CHECK(ca.manifest==a_manifest);CHECK(read_json(ca.manifest).at("tokens")==31000);CHECK(!fs::exists(a_file));
  CHECK(read_json(cb.manifest)==b_meta);CHECK(fs::exists(b_file));CHECK(read_json(setup.manifest)==setup_meta);
  const auto current=read_json(ca.manifest);const auto current_file=ca.state;const auto current_hash=sha_file(current_file);
  const int before_title=callbacks;
  CHECK(!ca.publish(16,digest("tiny unrelated title"),4,auxiliary,save('t',16),reason));
  CHECK(callbacks==before_title);CHECK(read_json(ca.manifest)==current);CHECK(sha_file(current_file)==current_hash);
  CHECK(!ca.publish(max_file_limit+1,digest("oversize"),35000,tools,save('x',32),reason));
  CHECK(callbacks==before_title);CHECK(read_json(ca.manifest)==current);CHECK(fs::exists(current_file));
  CHECK(!ca.publish(160,digest("failed I/O"),32000,tools,[&](const fs::path &p){++callbacks;bytes(p,'p',7);return size_t(0);},reason));
  CHECK(read_json(ca.manifest)==current);CHECK(sha_file(current_file)==current_hash);
  bytes(current_file,'z',160);CHECK(!ca.cached_metadata(verified,reason));
  bytes(current_file,'c',160);CHECK(ca.cached_metadata(verified,reason));
  ca.max_model=1;const auto before_budget=callbacks;
  CHECK(!ca.publish(160,digest("global quota refusal"),33000,tools,save('q',160),reason));
  CHECK(callbacks==before_budget);CHECK(read_json(ca.manifest)==current);CHECK(sha_file(current_file)==current_hash);
  CHECK(max_file_limit==80000000000ull);CHECK(process_ram_limit==10000000000ull);
  CHECK(ram_reserve==512ull*1024*1024);
  const uint64_t admission_floor=ram_reserve+stream_workspace;
  CHECK(!admit(1,admission_floor-1,0));
  CHECK(admit(1,admission_floor,0));
  CHECK(!admit(1,admission_floor,process_ram_limit-stream_workspace+1));
  CHECK(admit(1,admission_floor,process_ram_limit-stream_workspace));
  const auto detail=admission_detail(1,admission_floor-1,0);
  CHECK(detail.find("available_ram_bytes=")!=std::string::npos);
  std::cout<<checked<<" rolling namespace/policy checks passed; no model or server loaded\n";
  return 0;
 }catch(const std::exception &error){std::cerr<<"FAIL after "<<checked<<": "<<error.what()<<"\n";return 1;}
}
