#include "json.h"
#include "server-auto-ssd.h"
#include <iostream>
using server_auto_ssd::rolling_kind;
static unsigned checked=0;
#define CHECK(x) do { ++checked;if(!(x))throw std::runtime_error("check failed: " #x); }while(false)
int main(int argc,char **argv) {
 try {
  (void)argc;(void)argv;
  // Synthetic requests exercise the actual common_json wrapper. No private
  // saved request, persona, tool schema, evidence file or model is needed.
  const auto a=common_json::parse(R"({"messages":[{"role":"system","content":"synthetic setup"},{"role":"user","content":"synthetic chat A"},{"role":"assistant","tool_calls":[{"id":"read-a","type":"function"}]},{"role":"tool","tool_call_id":"read-a","content":"SYNTHETIC_A"}]})");
  auto final_a=common_json::parse(a.dump());
  final_a["messages"].push_back(common_json::parse(R"({"role":"assistant","content":"synthetic completed answer"})"));
  final_a["messages"].push_back(common_json::parse(R"({"role":"user","content":"continue synthetic A"})"));
  auto b=common_json::parse(a.dump());b["messages"][1]["content"]="synthetic chat B";
  const auto restart_a=common_json::parse(final_a.dump());
  CHECK(rolling_kind(a).empty());CHECK(rolling_kind(final_a).empty());CHECK(rolling_kind(restart_a).empty());
  const auto kind=rolling_kind(a,"stable-A");
  CHECK(server_auto_ssd::allowed_kind(kind));CHECK(kind.size()==72);
  CHECK(kind==rolling_kind(final_a,"stable-A"));CHECK(kind==rolling_kind(restart_a,"stable-A"));
  CHECK(kind==rolling_kind(b,"stable-A"));
  const auto ordinary=server_auto_ssd::json::parse(a.dump());
  CHECK(rolling_kind(ordinary).empty());CHECK(kind==rolling_kind(ordinary,"stable-A"));
  // Actual common_json iterators expose proxy references; stable identity
  // comes only from explicit request metadata, never message serialization.
  auto growth=common_json::parse(a.dump());
  growth["messages"].push_back(common_json::parse("{\"role\":\"assistant\",\"content\":\"GENERATED_NONCE\"}"));
  growth["messages"].push_back(common_json::parse("{\"role\":\"tool\",\"tool_call_id\":\"different\",\"content\":\"LATE_TOOL_NONCE\"}"));
  CHECK(rolling_kind(growth).empty());CHECK(rolling_kind(growth,"stable-A")==kind);
  for(size_t i=0;i<growth["messages"].size();++i)if(growth["messages"][i].value("role",std::string())=="tool")growth["messages"][i]["content"]="EDITED_TOOL_RETURN";
  CHECK(rolling_kind(growth,"stable-A")==kind); // namespace only, not proof of prefix validity
  CHECK(!server_auto_ssd::exact_prefix(40000,39000,38999));
  CHECK(rolling_kind(a,"stable-A")==rolling_kind(final_a,"stable-A"));
  CHECK(rolling_kind(a,"stable-A")==rolling_kind(b,"stable-A"));
  CHECK(rolling_kind(a,"stable-A")!=rolling_kind(a,"stable-B"));
  CHECK(rolling_kind(a,"stable-A")=="rolling_"+server_auto_ssd::digest("chat-id:stable-A"));
  auto metadata=common_json::parse(a.dump());metadata["metadata"]=common_json::parse("{\"cache_chat_id\":\"stable-A\"}");
  CHECK(rolling_kind(metadata)==rolling_kind(a,"stable-A"));
  CHECK(rolling_kind(metadata,"header-ID")!=rolling_kind(metadata));
  CHECK(rolling_kind(metadata,"header-ID")=="rolling_"+server_auto_ssd::digest("chat-id:header-ID"));
  CHECK(rolling_kind(a,std::string(1025,'x')).empty());
  const auto initial=common_json::parse("{\"messages\":[{\"role\":\"system\",\"content\":\"setup\"},{\"role\":\"user\",\"content\":\"hi\"}]}");
  CHECK(rolling_kind(initial).empty());CHECK(rolling_kind(initial,"stable-A")==kind);
  const auto no_user=common_json::parse("{\"messages\":[{\"role\":\"assistant\",\"content\":\"title\"}]}");
  CHECK(rolling_kind(no_user).empty());
  const auto reordered=common_json::parse("{\"messages\":[{\"content\":\"same\",\"role\":\"user\"},{\"content\":\"answer\",\"role\":\"assistant\"}]}");
  const auto normal=common_json::parse("{\"messages\":[{\"role\":\"user\",\"content\":\"same\"},{\"role\":\"assistant\",\"content\":\"answer\"}]}");
  CHECK(rolling_kind(reordered).empty());CHECK(rolling_kind(normal).empty());
  // Demonstrate that the former cross-wrapper object conversion really fails,
  // while the corrected first-user dump/parse path above succeeds.
  bool old_conversion_threw=false;
  try{const auto bad=server_auto_ssd::json(initial.at("messages").at(size_t(1)));(void)bad;}
  catch(const std::exception &){old_conversion_threw=true;}
  CHECK(old_conversion_threw);
  std::cout<<checked<<" ACTUAL common_json rolling checks passed; synthetic requests, no model/server calls\n";
  std::cout<<"A_NAMESPACE="<<kind<<"\nB_NAMESPACE="<<rolling_kind(b,"stable-B")<<"\n";
  return 0;
 }catch(const std::exception &error){std::cerr<<"FAIL after "<<checked<<": "<<error.what()<<"\n";return 1;}
}
