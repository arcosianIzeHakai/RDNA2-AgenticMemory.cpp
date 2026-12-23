#include "server-auto-ssd.h"
#include <iostream>
using namespace server_auto_ssd;
static constexpr uint64_t legacy_model_cap_fixture=80000000000ull;
static int checked=0;
#define CHECK(x) do { ++checked;if(!(x))throw std::runtime_error("check failed: " #x); }while(false)
static void write_json(const fs::path &p,const json &j){std::ofstream f(p,std::ios::binary);f<<j.dump();if(!f)throw std::runtime_error("test JSON write failed");}
static void bytes(const fs::path &p,const std::string&s){std::ofstream f(p,std::ios::binary|std::ios::trunc);f<<s;if(!f)throw std::runtime_error("test payload write failed");}
int main(int argc,char **argv) {
 try {
  if(argc!=3)throw std::runtime_error("expected preview policy and D test dir");
  const auto preview=read_json(fs::u8path(argv[1]));const fs::path base=fs::u8path(argv[2]);fs::create_directories(base);const auto data=base/"cache";fs::create_directories(data);
  auto policy_json=preview;policy_json["cache_dir"]=canonical(data.u8string());
  policy_json["max_file_bytes"]=legacy_model_cap_fixture;policy_json["max_model_bytes"]=legacy_model_cap_fixture;
  // Exercise the legacy on-disk shape: an absent disk-reserve key retains the
  // historical device reserve even though generated generic policies use 0.
  policy_json.erase("reserve_disk_bytes");
  for(auto &entry:policy_json.at("entries")){
   entry.erase("max_model_bytes");
   const auto model_dir=data/"models"/digest(entry.at("model_id").get<std::string>());fs::create_directories(model_dir);
   entry["cache_dir"]=canonical(model_dir.u8string());
  }
  const auto policy_path=base/"policy.json";write_json(policy_path,policy_json);
  constexpr uint64_t opt_in_ceiling=14000000000ull;
  CHECK(!admit(0,UINT64_MAX));CHECK(!admit(max_file_limit+1,UINT64_MAX));CHECK(admit(64,0,UINT64_MAX));CHECK(admit(64,stream_workspace+ram_reserve,0,opt_in_ceiling,ram_reserve));CHECK(!admit(64,stream_workspace+ram_reserve-1,0,opt_in_ceiling,ram_reserve));
  CHECK(max_file_limit==llama_storage::maximum_file_offset);CHECK(disk_admitted_limit(0,UINT64_MAX)==UINT64_MAX);
  CHECK(bounded_add_fits(UINT64_MAX-4,4,UINT64_MAX));CHECK(!bounded_add_fits(UINT64_MAX-4,5,UINT64_MAX));
  CHECK(!disk_admit(1,disk_commit_margin+1-1,0));CHECK(disk_admit(1,disk_commit_margin+1,0));
  CHECK(!disk_admit(1,disk_commit_margin+disk_reserve, disk_reserve));
  CHECK(disk_admit(1,disk_commit_margin+disk_reserve+1,disk_reserve));
  CHECK(has_disk_floor(disk_commit_margin,0));CHECK(!has_disk_floor(disk_commit_margin-1,0));
  CHECK(!has_disk_floor(UINT64_MAX,UINT64_MAX));
  CHECK(admit(64,2304ull*1024*1024)); // Observed 2.25 GiB free-RAM case must remain cache-eligible.
  CHECK(admit(max_file_limit,stream_workspace+ram_reserve,opt_in_ceiling-stream_workspace,opt_in_ceiling,ram_reserve));CHECK(!admit(max_file_limit,stream_workspace+ram_reserve,opt_in_ceiling-stream_workspace+1,opt_in_ceiling,ram_reserve));
  CHECK(uncached_tokens(100000,28704)==71296);CHECK(uncached_tokens(200000,28704)==171296);CHECK(uncached_tokens(200000,0)==200000);
  CHECK(!exact_prefix(24575,24576,24575));CHECK(!exact_prefix(24576,24576,24576));CHECK(exact_prefix(24577,24576,24576));CHECK(!exact_prefix(25000,24576,24575));
  CHECK(should_split(true,24576,24576));CHECK(!should_split(false,24576,24576));CHECK(!should_split(true,24575,24576));
  size_t reached=24499;while(reached<25000){++reached;if(should_split(true,reached,24576))break;}CHECK(reached==24576);
  CHECK(can_restore(true,false,false,false,false,0,0,0));CHECK(can_restore(true,true,true,true,false,0,0,0));CHECK(!can_restore(true,true,false,true,false,0,0,0));
  CHECK(!can_restore(true,true,true,false,false,0,0,0));CHECK(!can_restore(true,true,true,true,true,0,0,0));CHECK(can_restore(true,true,true,true,false,1,0,0));
  CHECK(!can_restore(true,true,true,true,false,0,1,0));CHECK(!can_restore(true,true,true,true,false,0,0,1));CHECK(!can_restore(false,false,false,false,false,0,0,0));
  CHECK(generation_present(true,false));CHECK(generation_present(false,true));CHECK(!generation_present(false,false));
  auto exact_admission_failure=decide_restore(true,27013,0,0,"RAM admission refused");
  CHECK(exact_admission_failure.outcome==restore_outcome::restore_failed);
  CHECK(exact_admission_failure.fail_closed);CHECK(exact_admission_failure.reason=="RAM admission refused");
  auto exact_corrupt=decide_restore(true,27013,0,0,"snapshot integrity failed");
  CHECK(exact_corrupt.outcome==restore_outcome::restore_failed);CHECK(exact_corrupt.fail_closed);
  CHECK(exact_corrupt.reason=="snapshot integrity failed");
  auto valid_alternate=decide_restore(true,27013,27100,0,"alternate valid candidate committed");
  CHECK(valid_alternate.outcome==restore_outcome::restored);CHECK(!valid_alternate.fail_closed);
  auto live_prefix=decide_restore(true,183,0,183,"exact candidate refused; retained live prefix");
  CHECK(live_prefix.outcome==restore_outcome::live_reuse);CHECK(!live_prefix.fail_closed);
  auto shorter_live=decide_restore(true,27013,0,183,"shorter live prefix cannot cover known candidate");
  CHECK(shorter_live.outcome==restore_outcome::restore_failed);CHECK(shorter_live.fail_closed);
  for (int task : {11, 12, 13}) {
   // Dense, hybrid and owned-draft restores share the same attempt markers.
   int owner=task;bool retry=true,committed=true;
   const size_t required=27013;
   for (int attempt=0;attempt<3;++attempt) {
    CHECK(!retire_restore_attempt(task+100,owner,retry,committed));
    CHECK(owner==task && retry && committed);
    CHECK(retire_restore_attempt(task,owner,retry,committed));
    CHECK(owner==-1 && !retry && !committed);
    CHECK(!exact_prefix(30000,required,183));
    const auto short_restore=decide_restore(true,required,0,183,"short prefix remains required");
    CHECK(short_restore.outcome==restore_outcome::restore_failed && short_restore.fail_closed);
    owner=task;retry=true;committed=true;
   }
  }
  auto exact_live=decide_restore(true,27013,0,27013,"live cache covers known candidate");
  CHECK(exact_live.outcome==restore_outcome::live_reuse);CHECK(!exact_live.fail_closed);
  auto changed_prefix=decide_restore(true,0,0,0,"saved prefix differs from request");
  CHECK(changed_prefix.outcome==restore_outcome::cache_miss);CHECK(!changed_prefix.fail_closed);
  auto first_cold=decide_restore(false,0,0,0);
  CHECK(first_cold.outcome==restore_outcome::cold_start);CHECK(!first_cold.fail_closed);
  CHECK(!first_cold.reason.empty());
  std::string reason;policy admitted;bool generic_policy_checked=false;
  for(const auto &e:policy_json.at("entries")){
   const auto &id=e.at("identity");for(const auto&kv:id.at("env").items())_putenv_s(kv.key().c_str(),kv.value().get<std::string>().c_str());_putenv_s("MSTY_AUTO_SSD_CACHE_DISABLED","");
   auto resolver=[&](const std::string&name){for(const auto&f:id.at("runtime_files"))if(f.at("name")==name)return f.at("path").get<std::string>();throw std::runtime_error("unexpected module name");};
   const auto model=id.at("model").at("path").get<std::string>();const auto mm=id.at("mmproj").is_null()?std::string():id.at("mmproj").at("path").get<std::string>();
   const auto projector=mm.empty() ? nullptr : input_generation::prepare(mm);
   policy good;const bool configured=good.configure(policy_path.u8string(),model,mm,id.at("config"),id.value("templates",json::object()),reason,resolver,{},projector);if(!configured)std::cerr<<"CONFIG_REASON="<<reason<<" MODEL="<<model<<"\n";CHECK(configured);CHECK(good.enabled);
   CHECK(good.max_file==disk_admitted_limit(policy_json.value("max_file_bytes",uint64_t(0)),max_file_limit));
   CHECK(good.max_model==legacy_model_cap_fixture);
   CHECK(good.reserve_disk_bytes==disk_reserve); // Legacy policy with no field keeps 20 GB.
   if(!generic_policy_checked) {
    auto generic_json=policy_json;generic_json["max_file_bytes"]=0;generic_json["max_model_bytes"]=0;generic_json["reserve_disk_bytes"]=0;
    for(auto &candidate:generic_json["entries"])candidate.erase("max_model_bytes");
    const auto generic_path=base/"generic-policy.json";write_json(generic_path,generic_json);
    policy generic;CHECK(generic.configure(generic_path.u8string(),model,mm,id.at("config"),id.value("templates",json::object()),reason,resolver,{},projector));
    CHECK(generic.max_file==llama_storage::maximum_file_offset);CHECK(generic.max_model==UINT64_MAX);CHECK(generic.reserve_disk_bytes==0);
    generic_json.erase("reserve_disk_bytes");write_json(generic_path,generic_json);policy generic_implicit_reserve;
    CHECK(generic_implicit_reserve.configure(generic_path.u8string(),model,mm,id.at("config"),id.value("templates",json::object()),reason,resolver,{},projector));
    CHECK(generic_implicit_reserve.reserve_disk_bytes==0);
    generic_json["max_file_bytes"]=120000000000ull;generic_json["max_model_bytes"]=180000000000ull;generic_json["reserve_disk_bytes"]=7000000000ull;
    write_json(generic_path,generic_json);policy explicit_large;
    CHECK(explicit_large.configure(generic_path.u8string(),model,mm,id.at("config"),id.value("templates",json::object()),reason,resolver,{},projector));
    CHECK(explicit_large.max_file==120000000000ull);CHECK(explicit_large.max_model==180000000000ull);CHECK(explicit_large.reserve_disk_bytes==7000000000ull);
    generic_policy_checked=true;
   }
   auto wrong_config=id.at("config");wrong_config["n_ctx"]=32;policy bad;CHECK(!bad.configure(policy_path.u8string(),model,mm,wrong_config,id.value("templates",json::object()),reason,resolver,{},projector));
    _putenv_s("MSTY_AUTO_SSD_CACHE_DISABLED","1");CHECK(bad.configure(policy_path.u8string(),model,mm,id.at("config"),id.value("templates",json::object()),reason,resolver,{},projector));CHECK(bad.enabled);_putenv_s("MSTY_AUTO_SSD_CACHE_DISABLED","");
   admitted=std::move(good);
  }
  CHECK(admitted.enabled);CHECK(!allowed_model("Impish_QWEN_7B-1M.i1-Q4_K_S.gguf"));
  const std::string prefix(64,'a'),toolhash(64,'b');int called=0;
  CHECK(!admitted.publish(max_file_limit+1,prefix,27013,toolhash,[&](const fs::path&){++called;return size_t(0);},reason));CHECK(called==0);
  {lock held(admitted.dir/"auto-v3.lock");CHECK(bool(held));lock competing(admitted.dir/"auto-v3.lock");CHECK(!bool(competing));CHECK(!admitted.publish(64,prefix,27013,toolhash,[&](const fs::path&){++called;return size_t(0);},reason));CHECK(called==0);}
  CHECK(admitted.publish(64,prefix,27013,toolhash,[&](const fs::path&p){bytes(p,std::string(64,'x'));return size_t(64);},reason));
  json meta;CHECK(admitted.cached_metadata(meta,reason));CHECK(meta.at("tokens")==27013);CHECK(meta.at("fingerprint")==admitted.fingerprint);
  const auto old_state=admitted.state,old_manifest=admitted.manifest;const auto old_hash=sha_file(old_state);const auto original_meta=read_json(old_manifest);
  // Payload corruption is rejected before any native state parser can be called.
  bytes(old_state,std::string(64,'z'));CHECK(!admitted.cached_metadata(meta,reason));bytes(old_state,std::string(64,'x'));CHECK(admitted.cached_metadata(meta,reason));
  auto invalid=original_meta;invalid["fingerprint"]=std::string(64,'0');write_json(old_manifest,invalid);CHECK(!admitted.cached_metadata(meta,reason));write_json(old_manifest,original_meta);
  invalid=original_meta;invalid["state_file"]="../manual-slot-cache.bin";write_json(old_manifest,invalid);CHECK(!admitted.cached_metadata(meta,reason));write_json(old_manifest,original_meta);
  invalid=original_meta;invalid["state_bytes"]=max_file_limit+1;write_json(old_manifest,invalid);CHECK(!admitted.cached_metadata(meta,reason));write_json(old_manifest,original_meta);
  // Failed save retains the complete committed generation and manifest.
  CHECK(!admitted.publish(64,prefix,27013,toolhash,[&](const fs::path&p){bytes(p,"partial");return size_t(0);},reason));CHECK(sha_file(old_state)==old_hash);CHECK(read_json(old_manifest)==original_meta);
  const auto fail_target=data/"blocked-manifest";fs::create_directories(fail_target);admitted.manifest=fail_target;
  CHECK(!admitted.publish(64,prefix,27013,toolhash,[&](const fs::path&p){bytes(p,std::string(64,'y'));return size_t(64);},reason));CHECK(fs::exists(old_state));CHECK(read_json(old_manifest)==original_meta);admitted.manifest=old_manifest;
  const auto manual=data/"manual-slot-cache-pilot.bin";bytes(manual,"preserve manual pilot");
  CHECK(admitted.publish(64,prefix,27013,toolhash,[&](const fs::path&p){bytes(p,std::string(64,'w'));return size_t(64);},reason));CHECK(!fs::exists(old_state));CHECK(fs::exists(admitted.state));CHECK(sha_file(manual)==digest("preserve manual pilot"));
  admitted.max_model=1;called=0;CHECK(!admitted.publish(64,prefix,27013,toolhash,[&](const fs::path&){++called;return size_t(64);},reason));CHECK(called==0);
  CHECK(should_split(true,27013,27013));CHECK(!should_split(true,27012,27013));
  CHECK(safe_lcp_keep(27013,40000,128,true)==27008);CHECK(safe_lcp_keep(27013,40000,1,true)==27013);
  CHECK(safe_lcp_keep(27013,40000,128,false)==0);CHECK(safe_lcp_keep(27013,40000,0,true)==0);
  CHECK(safe_lcp_keep(27013,40000,256,true)==0);CHECK(safe_lcp_keep(1,1,1,true)==0);
  CHECK(allowed_kind("setup"));CHECK(allowed_kind("turn"));CHECK(allowed_kind("tools_append"));
  int kinds=3;for(int k=4096;k<=9*4096;k+=4096){CHECK(allowed_kind("checkpoint_"+std::to_string(k)));++kinds;}CHECK(kinds==12);
  CHECK(!allowed_kind("checkpoint_0"));CHECK(!allowed_kind("checkpoint_128"));CHECK(!allowed_kind("checkpoint_40960"));CHECK(!allowed_kind("../setup"));
  admitted.max_model=legacy_model_cap_fixture;CHECK(admitted.cached_metadata(meta,reason,std::string(64,'c')));
  CHECK(meta.at("tool_schema_sha256")==toolhash);CHECK(meta.at("prefix_mode")=="incremental_pre_prompt_v1");
  const auto saved_setup=admitted.state;admitted.select_kind("tools_append");
  CHECK(admitted.publish(64,prefix,26991,toolhash,[&](const fs::path&p){bytes(p,std::string(64,'q'));return size_t(64);},reason));
  CHECK(admitted.cached_metadata(meta,reason));CHECK(meta.at("kind")=="tools_append");CHECK(meta.at("tokens")==26991);CHECK(fs::exists(saved_setup));
  admitted.select_kind("setup");CHECK(admitted.cached_metadata(meta,reason));CHECK(meta.at("tokens")==27013);
  // Each streamed HTTP response has its own child branch. Its first restore
  // must see the trusted parent rolling head, while every publication updates
  // only the child head. No model or inference APIs are used in this fixture.
  const std::string rolling_kind_name="rolling_"+digest("lineage-fixture");
  admitted.select_kind(rolling_kind_name);
  admitted.chain_profile="profile-lineage";admitted.chain_chat="chat-lineage";
  admitted.chain_branch="parent-branch";admitted.chain_restore_parent.clear();
  admitted.chain_setup_prefix.clear();
  const json chain_frames={{"target_bytes",12},{"checkpoint_bytes",0},{"draft_bytes",0},{"spec_bytes",0},{"has_spec",false}};
  const std::string parent_prefix=digest("parent prompt"),child_prefix=digest("child prompt");
  const std::string chain_tools=digest("tools");
  CHECK(admitted.publish_stream(12,chain_frames,parent_prefix,20,chain_tools,
    [&](llama_storage::write_sink &writer){const std::string payload(12,'P');writer.append(payload.data(),payload.size());return payload.size();},reason));
  const auto parent_node_id=admitted.storage_status().at("node_id").get<std::string>();
  admitted.chain_branch="child-branch";admitted.chain_restore_parent="parent-branch";
  CHECK(admitted.cached_chain_metadata(meta,true,nullptr));
  CHECK(meta.at("prefix_sha256")==parent_prefix);CHECK(meta.at("tokens")==20);
  admitted.storage_reader.reset();
  CHECK(admitted.publish_stream(12,chain_frames,child_prefix,21,chain_tools,
    [&](llama_storage::write_sink &writer){const std::string payload(12,'C');writer.append(payload.data(),payload.size());return payload.size();},reason));
  CHECK(admitted.storage_status().at("parent_node_id")==parent_node_id);
  CHECK(admitted.cached_chain_metadata(meta,true,nullptr));
  CHECK(meta.at("prefix_sha256")==child_prefix);CHECK(meta.at("tokens")==21);
  admitted.storage_reader.reset();
  policy parent_view=admitted;parent_view.chain_branch="parent-branch";parent_view.chain_restore_parent.clear();
  CHECK(parent_view.cached_chain_metadata(meta,true,nullptr));CHECK(meta.at("prefix_sha256")==parent_prefix);
  parent_view.storage_reader.reset();
  policy wrong_scope=admitted;wrong_scope.chain_chat="another-chat";wrong_scope.chain_branch="other-child";
  wrong_scope.chain_restore_parent="parent-branch";
  CHECK(!wrong_scope.cached_chain_metadata(meta,true,nullptr));
  std::cout<<"ASSERTIONS_PASSED="<<checked<<"\nPOLICY_IDENTITIES_VERIFIED="<<policy_json.at("entries").size()<<" (injected module lookup; no GPU/model calls)\n";return 0;
 }catch(const std::exception&e){std::cerr<<"FAIL after "<<checked<<": "<<e.what()<<"\n";return 1;}
}
