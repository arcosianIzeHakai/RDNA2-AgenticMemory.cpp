// Real D-only CPU storage transactions; no model weights, app state or GPU.
#include "server-auto-ssd.h"
#include <cstdio>

using namespace server_auto_ssd;
static unsigned checks=0;
#define CHECK(value) do { ++checks; if(!(value)) { std::fprintf(stderr,"line %d: %s\n",__LINE__,#value);throw std::runtime_error("publisher assertion failed"); } } while(0)

static std::string read_bytes(const fs::path &path) {
 std::ifstream in(path,std::ios::binary);return {std::istreambuf_iterator<char>(in),std::istreambuf_iterator<char>()};
}
static void write_bytes(const fs::path &path,const std::string &value) {
 std::ofstream out(path,std::ios::binary|std::ios::trunc);
 out.write(value.data(),std::streamsize(value.size()));out.close();
 if(!out)throw std::runtime_error("fixture could not write exact bytes");
}
int main() {
#if !defined(_WIN32)
 return 77;
#else
 const auto cwd=fs::absolute(fs::current_path());
 if(cwd.root_name()!=L"D:"){std::fputs("fixture must be on D:\n",stderr);return 1;}
 const auto fixture=cwd/("auto-ssd-stream-fixture-"+publication_nonce());
 try {
  CHECK(!fs::exists(fixture));CHECK(fs::create_directory(fixture));
  {
   const auto device=fixture/"device-policy";CHECK(fs::create_directory(device));
   const auto model=device/"fixture.gguf";write_bytes(model,"GGUF"+std::string(60,'\0'));
   for(const auto & name:loaded_runtime_modules())
    write_bytes(device/name,name);
   auto resolve=[&](const std::string &name){return (device/name).u8string();};
   const auto path=device/"policy.json";
   json settings={{"schema",policy_schema},{"prefix_mode",prefix_mode},{"cache_dir",device.u8string()},
                  {"entries",json::array()},{"reserve_ram_bytes",ram_reserve}};
   {
    const auto default_policy=settings;
    std::string reason;
    // A projector tail edit defeats length, timestamp and the legacy header
    // digest. Only the full digest can separate the two cache generations.
    const auto projector_path=device/"projector.gguf";
    const uint64_t projector_header=64ull*1024*1024;
    write_bytes(projector_path,"GGUF"+std::string(24,'p'));
    fs::resize_file(projector_path,projector_header+4096);
    const auto old_facts=facts(projector_path.u8string());
    const auto old_time=fs::last_write_time(projector_path);
    const auto header_hash=sha_file(projector_path,projector_header);
    const auto generic_path=device/"projector-generic.json",legacy_path=device/"projector-legacy.json",strong_path=device/"projector-strong.json";
    write_bytes(generic_path,default_policy.dump());
    auto scope=[](policy & cache){cache.chain_profile="vision";cache.chain_chat="chat";cache.chain_branch="branch";};
    std::string original_fingerprint,original_sha;
    {
     auto pin=input_generation::prepare(projector_path.u8string());
     policy native;
     CHECK(!native.configure(generic_path.u8string(),model.u8string(),projector_path.u8string(),json::object(),json::object(),reason,resolve));
     CHECK(native.configure(generic_path.u8string(),model.u8string(),projector_path.u8string(),json::object(),json::object(),reason,resolve,{},pin));
     original_sha=native.identity.at("mmproj").at("sha256");
     original_fingerprint=native.fingerprint;
     CHECK(hex64(original_sha));

     auto legacy_identity=native.identity;
     legacy_identity["mmproj"]=old_facts;
     legacy_identity["mmproj"]["header_bytes"]=projector_header;
     legacy_identity["mmproj"]["header_sha256"]=header_hash;
     const auto old_fingerprint=digest(legacy_identity.dump());
     auto legacy_policy=default_policy;
     legacy_policy["entries"].push_back({{"model_id",native.model_id},{"identity",legacy_identity},{"fingerprint",old_fingerprint}});
     write_bytes(legacy_path,legacy_policy.dump());
     policy promoted;
     CHECK(promoted.configure(legacy_path.u8string(),model.u8string(),projector_path.u8string(),json::object(),json::object(),reason,resolve,{},pin));
     CHECK(promoted.fingerprint==original_fingerprint && promoted.fingerprint!=old_fingerprint);
     CHECK(read_json(legacy_path)==legacy_policy);

     auto strong_policy=default_policy;
     strong_policy["entries"].push_back({{"model_id",native.model_id},{"identity",native.identity},{"fingerprint",original_fingerprint}});
     write_bytes(strong_path,strong_policy.dump());
     policy explicit_pin;
     CHECK(explicit_pin.configure(strong_path.u8string(),model.u8string(),projector_path.u8string(),json::object(),json::object(),reason,resolve,{},pin));
     CHECK(explicit_pin.fingerprint==original_fingerprint);

     scope(native);
     const std::string state="fixture vision snapshot";
     const auto frames=json{{"target_bytes",state.size()},{"checkpoint_bytes",0},{"draft_bytes",0},{"spec_bytes",0},{"has_spec",false}};
     auto save=[&](llama_storage::write_sink & sink){sink.append(state.data(),state.size());return state.size();};
     CHECK(native.publish_stream(state.size(),frames,digest("image prefix"),150,digest("tools"),save,reason));
     pin.reset(); // Configured policies still own the pin.
     HANDLE blocked=CreateFileW(projector_path.c_str(),GENERIC_WRITE,FILE_SHARE_READ,nullptr,OPEN_EXISTING,0,nullptr);
     CHECK(blocked==INVALID_HANDLE_VALUE && GetLastError()==ERROR_SHARING_VIOLATION);
    }
    auto reprobe=input_generation::prepare(projector_path.u8string());
    policy restart;
    CHECK(restart.configure(strong_path.u8string(),model.u8string(),projector_path.u8string(),json::object(),json::object(),reason,resolve,{},reprobe));
    scope(restart);
    json snapshot;
    CHECK(restart.has_snapshot_generation());
    CHECK(restart.cached_chain_metadata(snapshot,true,nullptr));
    CHECK(snapshot.at("fingerprint")==original_fingerprint);
    restart=policy{};
    reprobe.reset();
    {
     std::fstream edit(projector_path,std::ios::binary|std::ios::in|std::ios::out);
     edit.seekp(-1,std::ios::end);
     edit.put('q');
     CHECK(bool(edit));
    }
    fs::last_write_time(projector_path,old_time);
    CHECK(facts(projector_path.u8string())==old_facts);
    CHECK(sha_file(projector_path,projector_header)==header_hash);
    const auto new_pin=input_generation::prepare(projector_path.u8string());
    CHECK(new_pin->identity.at("sha256")!=original_sha);
    policy wrong,changed_projector,legacy_changed;
    CHECK(!wrong.configure(strong_path.u8string(),model.u8string(),projector_path.u8string(),json::object(),json::object(),reason,resolve,{},new_pin));
    CHECK(reason=="projector content hash mismatch");
    CHECK(changed_projector.configure(generic_path.u8string(),model.u8string(),projector_path.u8string(),json::object(),json::object(),reason,resolve,{},new_pin));
    scope(changed_projector);
    CHECK(changed_projector.fingerprint!=original_fingerprint);
    CHECK(!changed_projector.has_snapshot_generation());
    CHECK(!changed_projector.cached_chain_metadata(snapshot,true,nullptr));
    CHECK(legacy_changed.configure(legacy_path.u8string(),model.u8string(),projector_path.u8string(),json::object(),json::object(),reason,resolve,{},new_pin));
    CHECK(legacy_changed.fingerprint==changed_projector.fingerprint);
    scope(legacy_changed);
    CHECK(!legacy_changed.has_snapshot_generation());
   }
   auto check_policy=[&](uint64_t file,uint64_t model_total,uint64_t reserve,bool compress=false){
    write_bytes(path,settings.dump());
    policy configured;std::string why;
    CHECK(configured.configure(path.u8string(),model.u8string(),"",json::object(),json::object(),why,resolve));
    CHECK(configured.max_file==file);CHECK(configured.max_model==model_total);
    CHECK(configured.reserve_disk_bytes==reserve);
    CHECK(configured.compress_chain_prefix==compress);
    CHECK(configured.chain_options().compress_blocks==compress);
   };
   check_policy(llama_storage::maximum_file_offset,UINT64_MAX,0);
   settings["max_file_bytes"]=80'000'000'000ull;
   settings["max_model_bytes"]=80'000'000'000ull;
   check_policy(80'000'000'000ull,80'000'000'000ull,disk_reserve);
   settings["max_file_bytes"]=120'000'000'000ull;
   settings["max_model_bytes"]=180'000'000'000ull;
   settings["reserve_disk_bytes"]=7'000'000'000ull;
   check_policy(120'000'000'000ull,180'000'000'000ull,7'000'000'000ull);
   settings["compress_prefix_chain"]=true;
   check_policy(120'000'000'000ull,180'000'000'000ull,7'000'000'000ull,true);
   settings.erase("compress_prefix_chain");
   settings["max_model_bytes"]=-1;write_bytes(path,settings.dump());
   policy invalid;std::string why;
   CHECK(!invalid.configure(path.u8string(),model.u8string(),"",json::object(),json::object(),why,resolve));
   CHECK(why.find("invalid storage integer: max_model_bytes")!=std::string::npos);
  }
  policy cache;cache.enabled=true;cache.dir=cache_io_path(fixture);cache.storage_profile_root=cache.dir;
  cache.reserve_disk_bytes=0;CHECK(cache.chain_options().stream.reserve_disk_bytes==0);
  CHECK(!cache.chain_options().segment_boundaries);
  cache.model_id="cpu-fixture.gguf";cache.fingerprint=digest("cpu-fixture-identity");cache.select_kind("setup");
  auto exact_failure=decide_restore(true,100,0,0,"admission refused");
  CHECK(exact_failure.outcome==restore_outcome::restore_failed && exact_failure.fail_closed);
  auto alternate_wins=decide_restore(true,100,101,0,"verified alternate committed");
  CHECK(alternate_wins.outcome==restore_outcome::restored && !alternate_wins.fail_closed);
  auto shorter_live_fails=decide_restore(true,100,0,42,"shorter live prefix");
  CHECK(shorter_live_fails.outcome==restore_outcome::restore_failed && shorter_live_fails.fail_closed);
  auto complete_live_passes=decide_restore(true,100,0,100,"live prefix covers candidate");
  CHECK(complete_live_passes.outcome==restore_outcome::live_reuse && !complete_live_passes.fail_closed);
  auto changed_prefix=decide_restore(true,0,0,0,"no compatible generation");
  CHECK(changed_prefix.outcome==restore_outcome::cache_miss && !changed_prefix.fail_closed);
  auto unreadable_generation=decide_restore(true,0,0,0,"scoped generation metadata corrupt",true);
  CHECK(unreadable_generation.outcome==restore_outcome::restore_failed && unreadable_generation.fail_closed);
  CHECK(unreadable_generation.reason=="scoped generation metadata corrupt");
  auto first_cold=decide_restore(false,0,0,0);
  CHECK(first_cold.outcome==restore_outcome::cold_start && !first_cold.fail_closed);
  const auto prefix=digest("prefix"),tools=digest("tools");
  std::vector<unsigned char> data(256*1024);
  for(size_t i=0;i<data.size();++i)data[i]=static_cast<unsigned char>((i*37+i/17)%251);
  const json frames={{"target_bytes",data.size()},{"checkpoint_bytes",0},{"draft_bytes",0},{"spec_bytes",0},{"has_spec",false}};
  auto save=[&](llama_storage::write_sink &writer){writer.append(data.data(),data.size());return data.size();};
  std::string reason;
  CHECK(!cache.publish_stream(data.size(),frames,prefix,100,tools,save,reason,true));
  CHECK(reason.find("requires a same-branch prefix-chain scope")!=std::string::npos);
  CHECK(!fs::exists(cache.manifest));
  CHECK(cache.publish_stream(data.size(),frames,prefix,100,tools,save,reason));
  CHECK(reason=="saved");CHECK(fs::exists(cache.state));
  const auto first_state=cache.state;const auto first_pointer=read_bytes(cache.manifest);
  json metadata;CHECK(cache.cached_metadata(metadata,reason));
  CHECK(metadata.at("schema")==4);CHECK(!metadata.contains("state_sha256"));
  CHECK(metadata.at("frames")==frames);CHECK(cache.framed_state && cache.storage_reader);
  std::vector<unsigned char> actual(data.size());cache.storage_reader->read_at(0,actual.data(),actual.size());CHECK(actual==data);
  CHECK(cache.storage_status().at("stage_intervals_overlap")==true);

  auto throwing=[&](llama_storage::write_sink &writer)->size_t {writer.append(data.data(),65536);throw std::runtime_error("injected producer failure");};
  CHECK(!cache.publish_stream(data.size(),frames,prefix,100,tools,throwing,reason));
  CHECK(read_bytes(cache.manifest)==first_pointer);CHECK(fs::exists(first_state));
  auto wrong_count=[&](llama_storage::write_sink &writer){writer.append(data.data(),data.size());return data.size()-1;};
  CHECK(!cache.publish_stream(data.size(),frames,prefix,100,tools,wrong_count,reason));
  CHECK(read_bytes(cache.manifest)==first_pointer);CHECK(fs::exists(first_state));
  auto mismatched_frames=frames;mismatched_frames["checkpoint_bytes"]=1;
  CHECK(!cache.publish_stream(data.size(),mismatched_frames,prefix,100,tools,save,reason));
  CHECK(read_bytes(cache.manifest)==first_pointer);
  CHECK(!cache.publish_stream(data.size(),frames,prefix,10,digest("different-tools"),save,reason));
  CHECK(reason.find("retained larger")!=std::string::npos);CHECK(read_bytes(cache.manifest)==first_pointer);

  cache.storage_reader.reset();
  CHECK(cache.publish_stream(data.size(),frames,digest("larger-prefix"),101,tools,save,reason));
  CHECK(cache.state!=first_state);CHECK(!fs::exists(first_state));
  CHECK(cache.cached_metadata(metadata,reason));cache.storage_reader.reset();
  // Unknown lock bytes must be preserved; CREATE_NEW never opens/truncates it.
  const auto lock_path=cache.dir/"auto-v3.lock";
  {std::ofstream out(lock_path,std::ios::binary);out<<"foreign lock sentinel";}
  {server_auto_ssd::lock legacy_restore_lock(lock_path);CHECK(!legacy_restore_lock);}
  CHECK(read_bytes(lock_path)=="foreign lock sentinel");
  CHECK(!cache.publish_stream(data.size(),frames,prefix,102,tools,save,reason));
  CHECK(read_bytes(lock_path)=="foreign lock sentinel");CHECK(fs::remove(lock_path));

  // A corrupt regular manifest self-heals by preserving its exact bytes under
  // a NOreplace quarantine name, never by deleting unknown content.
  const std::string corrupt="{broken-json-but-preserve-these-bytes";
  {std::ofstream out(cache.manifest,std::ios::binary|std::ios::trunc);out<<corrupt;}
  CHECK(cache.publish_stream(data.size(),frames,prefix,103,tools,save,reason));
  CHECK(cache.cached_metadata(metadata,reason));cache.storage_reader.reset();
  unsigned quarantined=0;
  for(const auto &entry:fs::directory_iterator(cache.dir))if(entry.path().filename().u8string().find(".corrupt-")!=std::string::npos) {
   CHECK(read_bytes(entry.path())==corrupt);++quarantined;
  }
  CHECK(quarantined==1);
  CHECK(cache.storage_status().at("manifest_recovery").at("action")=="quarantined_regular_pointer");
  // Legacy verification must retain the SAME input generation through restore,
  // rather than hashing a pathname and releasing it before a second open.
  const std::string legacy_bytes="legacy transport pin fixture";
  const auto legacy_hash=digest(legacy_bytes);
  const std::string legacy_name="auto-v3-"+cache.model_slot+"-"+legacy_hash+".bin";
  const auto legacy_path=cache.dir/legacy_name;
  {std::ofstream out(legacy_path,std::ios::binary);out<<legacy_bytes;}
  json legacy={{"schema",3},{"prefix_mode",prefix_mode},{"kind",cache.kind},{"model_id",cache.model_id},
   {"fingerprint",cache.fingerprint},{"tokens",100},{"state_file",legacy_name},{"state_bytes",legacy_bytes.size()},{"state_sha256",legacy_hash}};
  {std::ofstream out(cache.manifest,std::ios::binary|std::ios::trunc);out<<legacy.dump();}
  cache.select_kind("setup");CHECK(cache.cached_metadata(metadata,reason));CHECK(bool(cache.legacy_reader_pin));
  HANDLE denied=CreateFileW(legacy_path.c_str(),GENERIC_WRITE,FILE_SHARE_READ|FILE_SHARE_WRITE|FILE_SHARE_DELETE,
   nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
  CHECK(denied==INVALID_HANDLE_VALUE);
  CHECK(!MoveFileExW(legacy_path.c_str(),(cache.dir/"must-not-replace.bin").c_str(),0));
  CHECK(fs::exists(legacy_path));
  cache.legacy_reader_pin.reset();
  HANDLE allowed=CreateFileW(legacy_path.c_str(),GENERIC_WRITE,FILE_SHARE_READ|FILE_SHARE_WRITE|FILE_SHARE_DELETE,
   nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
  CHECK(allowed!=INVALID_HANDLE_VALUE);CloseHandle(allowed);
  // Native chain frames are authenticated inside the immutable node. The
  // branch head is the only publication transaction, not a second flat file.
  policy chained=cache;
  chained.chain_profile="profile-A";chained.chain_chat="chat-A";chained.chain_branch="branch-A";
  chained.select_kind("setup");
  CHECK(chained.publish_stream(data.size(),frames,prefix,100,tools,save,reason));
  const bool chain_metadata_ok=chained.cached_metadata(metadata,reason);
  if(!chain_metadata_ok)std::fprintf(stderr,"native chain metadata: %s\n",reason.c_str());
  CHECK(chain_metadata_ok);CHECK(metadata.at("schema")==5);
  CHECK(chained.storage_reader->descriptor().format_version==2);
  const auto setup_node=storage_hex(chained.storage_reader->descriptor().root);
  chained.storage_reader.reset();
  chained.chain_setup_prefix=prefix;
  chained.select_kind("rolling_"+digest("chat-A"));
  CHECK(chained.publish_stream(data.size(),frames,prefix,100,tools,save,reason));
  CHECK(chained.storage_status().at("parent_node_id")==setup_node);
  CHECK(chained.cached_metadata(metadata,reason));CHECK(metadata.at("frames")==frames);
  actual.assign(data.size(),0);chained.storage_reader->read_at(0,actual.data(),actual.size());CHECK(actual==data);
  chained.storage_reader.reset();
  const auto stable_root=metadata.at("storage").at("root");
  CHECK(!chained.publish_stream(data.size(),frames,digest("failed-new-chain"),101,tools,throwing,reason));
  CHECK(chained.cached_metadata(metadata,reason));CHECK(metadata.at("storage").at("root")==stable_root);
  chained.storage_reader.reset();
  policy other_chat=chained;other_chat.chain_chat="chat-B";
  CHECK(!other_chat.cached_metadata(metadata,reason));CHECK(!other_chat.storage_reader);
  policy other_branch=chained;other_branch.chain_branch="branch-B";
  CHECK(!other_branch.cached_metadata(metadata,reason));CHECK(!other_branch.storage_reader);
  data[11]^=1;const auto grown_prefix=digest("changed native chain");
  CHECK(chained.publish_stream(data.size(),frames,grown_prefix,102,tools,save,reason));
  CHECK(chained.cached_metadata(metadata,reason));CHECK(metadata.at("prefix_sha256")==grown_prefix);
  actual.assign(data.size(),0);chained.storage_reader->read_at(0,actual.data(),actual.size());CHECK(actual==data);
  chained.storage_reader.reset();
  CHECK(chained.publish_stream(data.size(),frames,grown_prefix,102,tools,save,reason,true));
  CHECK(reason=="retained identical authenticated prefix-chain generation");
  chained.storage_reader.reset();
  CHECK(!chained.publish_stream(data.size(),frames,digest("equal token count replacement"),102,tools,save,reason,true));
  CHECK(reason.find("token count >= requested")!=std::string::npos);
  CHECK(!chained.publish_stream(data.size(),frames,digest("shorter token count replacement"),101,tools,save,reason,true));
  CHECK(reason.find("token count >= requested")!=std::string::npos);
  CHECK(chained.cached_metadata(metadata,reason));CHECK(metadata.at("prefix_sha256")==grown_prefix);
  chained.storage_reader.reset();
  const auto extended_prefix=digest("extended protected chain prefix");
  CHECK(chained.publish_stream(data.size(),frames,extended_prefix,103,tools,save,reason,true));
  CHECK(chained.cached_metadata(metadata,reason));CHECK(metadata.at("prefix_sha256")==extended_prefix);
  chained.storage_reader.reset();
  std::atomic<bool> idle_cancel{true};
  chained.transient_abort=[](void *p){return static_cast<std::atomic<bool> *>(p)->load();};
  chained.transient_abort_data=&idle_cancel;
  CHECK(!chained.publish_stream(data.size(),frames,digest("cancelled idle export"),103,tools,save,reason));
  chained.transient_abort=nullptr;chained.transient_abort_data=nullptr;
  CHECK(chained.cached_metadata(metadata,reason));CHECK(metadata.at("prefix_sha256")==extended_prefix);
  chained.storage_reader.reset();
  // Model-free lineage regression in its own cache tree: an HTTP child branch
  // restores from its trusted parent's rolling head, then publishes a private
  // child head without replacing the parent's durable generation.
  const auto lineage_root=fixture/"lineage-cache";CHECK(fs::create_directory(lineage_root));
  policy lineage;lineage.enabled=true;lineage.dir=cache_io_path(lineage_root);lineage.storage_profile_root=lineage.dir;
  lineage.model_id="cpu-lineage-fixture.gguf";lineage.fingerprint=digest("cpu-lineage-identity");
  const std::string rolling_kind="rolling_"+digest("lineage-fixture");
  lineage.select_kind(rolling_kind);lineage.chain_profile="profile-lineage";
  lineage.chain_chat="chat-lineage";lineage.chain_branch="parent-branch";
  const auto parent_prefix=digest("lineage parent prompt"),child_prefix=digest("lineage child prompt");
  const auto lineage_frames=json{{"target_bytes",data.size()},{"checkpoint_bytes",0},{"draft_bytes",0},{"spec_bytes",0},{"has_spec",false}};
  CHECK(!lineage.has_snapshot_generation());
  CHECK(lineage.publish_stream(data.size(),lineage_frames,parent_prefix,100,tools,save,reason));
  const auto parent_node=lineage.storage_status().at("node_id");
  policy regenerated=lineage;
  regenerated.chain_branch="regenerated-response";
  regenerated.chain_restore_parent="input-only-parent";
  regenerated.chain_restore_prior="parent-branch";
  CHECK(regenerated.has_snapshot_generation());
  CHECK(regenerated.cached_chain_metadata(metadata,true,nullptr));
  CHECK(metadata.at("prefix_sha256")==parent_prefix);
  regenerated.storage_reader.reset();
  regenerated.chain_chat="other-chat";
  CHECK(!regenerated.has_snapshot_generation());
  CHECK(!regenerated.cached_chain_metadata(metadata,true,nullptr));
  lineage.chain_branch="child-branch";lineage.chain_restore_parent="parent-branch";
  CHECK(lineage.has_snapshot_generation()); // Parent head counts before child restore.
  CHECK(lineage.cached_chain_metadata(metadata,true,nullptr));
  CHECK(metadata.at("prefix_sha256")==parent_prefix);
  lineage.storage_reader.reset();
  data[0]^=1;
  CHECK(lineage.publish_stream(data.size(),lineage_frames,child_prefix,101,tools,save,reason));
  CHECK(lineage.storage_status().at("parent_node_id")==parent_node);
  CHECK(lineage.has_snapshot_generation());
  CHECK(lineage.cached_chain_metadata(metadata,true,nullptr));
  CHECK(metadata.at("prefix_sha256")==child_prefix); // Child head takes precedence over parent.
  lineage.storage_reader.reset();
  fs::path child_head;
  for(const auto & scope:fs::directory_iterator(lineage.chain_root()/"scopes")) {
   const auto heads=scope.path()/"heads";
   if(!fs::is_directory(heads))continue;
   for(const auto & entry:fs::directory_iterator(heads)) {
    try {if(json::parse(read_bytes(entry.path())).value("branch_id",std::string())==lineage.chain_branch_key())child_head=entry.path();}
    catch(const std::exception &) {}
   }
  }
  CHECK(!child_head.empty());
  const auto valid_child_head=read_bytes(child_head);
  write_bytes(child_head,"corrupt scoped head metadata");
  CHECK(lineage.has_snapshot_generation()); // Presence is a hint, not validation.
  json corrupt_metadata;std::string corrupt_reason;
  CHECK(!lineage.cached_metadata(corrupt_metadata,corrupt_reason));CHECK(!corrupt_reason.empty());
  const auto corrupt_decision=decide_restore(true,0,0,0,corrupt_reason,true);
  CHECK(corrupt_decision.outcome==restore_outcome::restore_failed && corrupt_decision.fail_closed);
  CHECK(corrupt_decision.reason==corrupt_reason); // Preserve the actual open/metadata error.
  write_bytes(child_head,valid_child_head);
  policy parent_view=lineage;parent_view.chain_branch="parent-branch";parent_view.chain_restore_parent.clear();
  CHECK(parent_view.cached_chain_metadata(metadata,true,nullptr));
  CHECK(metadata.at("prefix_sha256")==parent_prefix); // Child publication left parent head unchanged.
  parent_view.storage_reader.reset();
  policy foreign_scope=lineage;foreign_scope.chain_chat="other-chat";foreign_scope.chain_branch="foreign-child";
  CHECK(!foreign_scope.has_snapshot_generation());
  CHECK(!foreign_scope.cached_chain_metadata(metadata,true,nullptr));

  // A document worker shares the model/profile setup prefix, but owns a
  // separate conversation and cache branch from the parent user chat.
  const auto worker_root=fixture/"worker-cache";CHECK(fs::create_directory(worker_root));
  std::vector<unsigned char> setup_bytes(192*1024);
  for(size_t i=0;i<setup_bytes.size();++i)setup_bytes[i]=static_cast<unsigned char>((i*13+i/29)%251);
  const auto worker_frames=json{{"target_bytes",setup_bytes.size()},{"checkpoint_bytes",0},
   {"draft_bytes",0},{"spec_bytes",0},{"has_spec",false}};
  auto save_exact=[&](const std::vector<unsigned char> &bytes,llama_storage::write_sink &writer) {
   writer.append(bytes.data(),bytes.size());return bytes.size();
  };
  const auto shared_setup_prefix=digest("same static setup prefix");
  const auto worker_tools=digest("same model tool schema");
  policy user_chat;user_chat.enabled=true;user_chat.dir=cache_io_path(worker_root);
  user_chat.storage_profile_root=user_chat.dir;user_chat.model_id="same-fake-model.gguf";
  user_chat.fingerprint=digest("same-fake-model-fingerprint");
  user_chat.chain_profile="same-profile";user_chat.chain_chat="parent-user-chat";
  user_chat.chain_branch="parent-user-branch";user_chat.select_kind("setup");
  CHECK(user_chat.publish_stream(setup_bytes.size(),worker_frames,shared_setup_prefix,100,
   worker_tools,[&](llama_storage::write_sink &writer){return save_exact(setup_bytes,writer);},reason));
  const auto shared_setup_node=user_chat.storage_status().at("node_id").get<std::string>();

  const auto user_request=json{{"messages",json::array({json{{"role","user"},{"content","continue the parent chat"}}})},
   {"metadata",json{{"chat_id","parent-user-chat"}}}};
  const auto user_rolling_kind=server_auto_ssd::rolling_kind(user_request,"parent-user-chat");
  CHECK(allowed_kind(user_rolling_kind));
  user_chat.chain_setup_prefix=shared_setup_prefix;
  user_chat.select_kind(user_rolling_kind);
  std::vector<unsigned char> user_rolling=setup_bytes;user_rolling[7]^=0x53;
  CHECK(user_chat.publish_stream(user_rolling.size(),worker_frames,digest("parent chat rolling prefix"),101,
   worker_tools,[&](llama_storage::write_sink &writer){return save_exact(user_rolling,writer);},reason));
  const auto user_rolling_node=user_chat.storage_status().at("node_id").get<std::string>();

  policy document_worker=user_chat;document_worker.chain_chat="document-worker-chat";
  document_worker.chain_branch="document-worker-branch";
  document_worker.select_kind("setup");
  CHECK(document_worker.cached_chain_metadata(metadata,true,nullptr));
  CHECK(metadata.at("prefix_sha256")==shared_setup_prefix);
  CHECK(storage_hex(document_worker.storage_reader->descriptor().root)==shared_setup_node);
  std::vector<unsigned char> restored_setup(setup_bytes.size());
  document_worker.storage_reader->read_at(0,restored_setup.data(),restored_setup.size());
  CHECK(restored_setup==setup_bytes);document_worker.storage_reader.reset();

  // 1263 - versioned setup-prefix compression: enabling the policy option
  // reaches the chain writer, a compressed setup generation round-trips
  // byte-exactly, and its prefix identity is unchanged.
  {
   policy compressed_setup=user_chat;
   CHECK(!user_chat.chain_options().compress_blocks);
   compressed_setup.compress_chain_prefix=true;
   CHECK(compressed_setup.chain_options().compress_blocks);
   compressed_setup.chain_profile="compressed-profile";
   compressed_setup.select_kind("setup");
   CHECK(compressed_setup.publish_stream(setup_bytes.size(),worker_frames,shared_setup_prefix,100,
    worker_tools,[&](llama_storage::write_sink &writer){return save_exact(setup_bytes,writer);},reason));
   CHECK(compressed_setup.cached_chain_metadata(metadata,true,nullptr));
   CHECK(metadata.at("prefix_sha256")==shared_setup_prefix);
   std::vector<unsigned char> compressed_restored(setup_bytes.size());
   compressed_setup.storage_reader->read_at(0,compressed_restored.data(),compressed_restored.size());
   CHECK(compressed_restored==setup_bytes);
   compressed_setup.storage_reader.reset();
   const auto compressed_node=compressed_setup.storage_status().at("node_id").get<std::string>();
   fs::path compressed_node_path;
   for(const auto & entry:fs::recursive_directory_iterator(compressed_setup.chain_root()))
    if(entry.path().filename().u8string()==compressed_node+".json")compressed_node_path=entry.path();
   CHECK(!compressed_node_path.empty());
   const auto compressed_header=json::parse(read_bytes(compressed_node_path));
   CHECK(compressed_header.at("schema")==3 && compressed_header.at("compression_version")==1);
   bool any_stored=false;
   for(const auto & ref:compressed_header.at("blocks"))
    if(ref.contains("stored_bytes") && ref.at("stored_bytes").get<uint64_t>()<ref.at("bytes").get<uint64_t>())any_stored=true;
   CHECK(any_stored);
  }

  const auto worker_request=json{{"messages",json::array({json{{"role","user"},{"content","summarize this document"}}})},
   {"metadata",json{{"chat_id","document-worker-chat"}}}};
  const auto worker_rolling_kind=server_auto_ssd::rolling_kind(worker_request,"document-worker-chat");
  CHECK(allowed_kind(worker_rolling_kind) && worker_rolling_kind!=user_rolling_kind);
  document_worker.chain_setup_prefix=shared_setup_prefix;
  document_worker.select_kind(worker_rolling_kind);
  std::vector<unsigned char> worker_rolling=setup_bytes;worker_rolling[11]^=0xa7;
  CHECK(document_worker.publish_stream(worker_rolling.size(),worker_frames,digest("worker rolling prefix"),101,
   worker_tools,[&](llama_storage::write_sink &writer){return save_exact(worker_rolling,writer);},reason));
  CHECK(document_worker.storage_status().at("parent_node_id")==shared_setup_node);
  const auto worker_rolling_node=document_worker.storage_status().at("node_id").get<std::string>();
  CHECK(worker_rolling_node!=user_rolling_node);
  CHECK(document_worker.cached_chain_metadata(metadata,true,nullptr));
  std::vector<unsigned char> restored_worker_rolling(worker_rolling.size());
  document_worker.storage_reader->read_at(0,restored_worker_rolling.data(),restored_worker_rolling.size());
  CHECK(restored_worker_rolling==worker_rolling);document_worker.storage_reader.reset();

  // The worker's interval checkpoint has its own kind/branch and still uses
  // the verified shared setup as its immutable parent.
  document_worker.select_kind("checkpoint_4096");
  worker_rolling[19]^=0x2b;
  CHECK(document_worker.publish_stream(worker_rolling.size(),worker_frames,digest("worker interval prefix"),102,
   worker_tools,[&](llama_storage::write_sink &writer){return save_exact(worker_rolling,writer);},reason));
  CHECK(document_worker.storage_status().at("parent_node_id")==shared_setup_node);
  CHECK(document_worker.cached_chain_metadata(metadata,true,nullptr));
  std::vector<unsigned char> restored_worker_interval(worker_rolling.size());
  document_worker.storage_reader->read_at(0,restored_worker_interval.data(),restored_worker_interval.size());
  CHECK(restored_worker_interval==worker_rolling);document_worker.storage_reader.reset();

  // Worker publications leave both user rolling and shared setup heads intact.
  user_chat.select_kind(user_rolling_kind);
  CHECK(user_chat.cached_chain_metadata(metadata,true,nullptr));
  CHECK(storage_hex(user_chat.storage_reader->descriptor().root)==user_rolling_node);
  CHECK(metadata.at("prefix_sha256")==digest("parent chat rolling prefix"));
  user_chat.storage_reader.reset();
  user_chat.select_kind("setup");
  CHECK(user_chat.cached_chain_metadata(metadata,true,nullptr));
  CHECK(storage_hex(user_chat.storage_reader->descriptor().root)==shared_setup_node);
  user_chat.storage_reader.reset();

  // 1262 - a KV cartridge: export the shared setup generation from one cache
  // root, import it into a second root, and let the ordinary setup-prefix
  // restore path consume it there.
  {
   const auto cartridge_dir=fixture/"cartridge-export";
   CHECK(user_chat.export_setup_cartridge(cartridge_dir.u8string(),reason));
   CHECK(fs::exists(cartridge_dir/"manifest.json") && fs::exists(cartridge_dir/"payload.bin"));
   const auto cartridge_root=fixture/"cartridge-cache";CHECK(fs::create_directory(cartridge_root));
   policy cartridge;cartridge.enabled=true;cartridge.dir=cache_io_path(cartridge_root);
   cartridge.storage_profile_root=cartridge.dir;cartridge.model_id=user_chat.model_id;
   cartridge.fingerprint=user_chat.fingerprint;cartridge.chain_profile=user_chat.chain_profile;
   cartridge.chain_chat="cartridge-chat";cartridge.chain_branch="cartridge-branch";
   CHECK(cartridge.import_setup_cartridge(cartridge_dir.u8string(),reason));
   CHECK(cartridge.chain_setup_prefix==shared_setup_prefix);
   auto shared_identity=cartridge.chain_identity();shared_identity.conversation_id.clear();
   auto imported=llama_storage_chain::reader::try_open_head(cartridge.chain_root().u8string(),
    shared_identity,"shared",cartridge.chain_options());
   CHECK(bool(imported));
   CHECK(imported->info().prefix_hash==shared_setup_prefix);
   std::vector<unsigned char> imported_bytes(setup_bytes.size());
   imported->read_at(0,imported_bytes.data(),imported_bytes.size());
   CHECK(imported_bytes==setup_bytes);
   const auto imported_node=imported->info().node_id;
   imported->cancel_and_drain();imported.reset();
   // Idempotent re-import; a foreign model identity is refused.
   CHECK(cartridge.import_setup_cartridge(cartridge_dir.u8string(),reason));
   policy foreign=cartridge;foreign.model_id="another-model.gguf";
   CHECK(!foreign.import_setup_cartridge(cartridge_dir.u8string(),reason));
   CHECK(reason.find("another model identity")!=std::string::npos);
   // A tampered payload is refused by its digest.
   const auto tampered=fixture/"cartridge-tampered";
   fs::copy(cartridge_dir,tampered,fs::copy_options::recursive);
   {
    std::fstream payload(tampered/"payload.bin",std::ios::binary|std::ios::in|std::ios::out);
    char byte=0;payload.read(&byte,1);byte^=0x5a;payload.seekp(0);payload.write(&byte,1);payload.flush();
    CHECK(bool(payload));
   }
   CHECK(!cartridge.import_setup_cartridge(tampered.u8string(),reason));
   CHECK(reason.find("payload hash")!=std::string::npos);
   // The normal rolling restore consumes the imported setup as its parent.
   cartridge.select_kind(worker_rolling_kind);
   CHECK(cartridge.publish_stream(worker_rolling.size(),worker_frames,digest("cartridge rolling prefix"),101,
    worker_tools,[&](llama_storage::write_sink &writer){return save_exact(worker_rolling,writer);},reason));
   CHECK(cartridge.storage_status().at("parent_node_id")==imported_node);
   cartridge.storage_reader.reset();
  }

  policy other_profile=document_worker;other_profile.chain_profile="different-profile";
  other_profile.select_kind("setup");
  CHECK(!other_profile.cached_chain_metadata(metadata,true,nullptr));
  CHECK(!other_profile.storage_reader);
  // Independent candidate kinds: a damaged higher-ranked node must not prevent
  // inspection of a healthy lower-ranked generation. No model state is involved.
  const auto recovery_root=fixture/"candidate-recovery";CHECK(fs::create_directory(recovery_root));
  policy older;older.enabled=true;older.dir=cache_io_path(recovery_root);
  older.storage_profile_root=older.dir;older.model_id="candidate-fixture.gguf";
  older.fingerprint=digest("candidate fixture identity");older.chain_profile="candidate-profile";
  older.chain_chat="candidate-chat";older.chain_branch="candidate-branch";
  older.select_kind("checkpoint_4096");
  CHECK(older.publish_stream(data.size(),frames,digest("older prefix"),80,tools,save,reason));
  older.storage_reader.reset();
  policy newest=older;newest.select_kind(rolling_kind);
  CHECK(newest.publish_stream(data.size(),frames,digest("newest prefix"),100,tools,save,reason));
  const auto newest_id=newest.storage_status().at("node_id").get<std::string>();
  newest.storage_reader.reset();
  fs::path newest_node;
  for(const auto &entry:fs::recursive_directory_iterator(newest.chain_root()))
   if(entry.is_regular_file() && entry.path().filename().u8string()==newest_id+".json")newest_node=entry.path();
  CHECK(!newest_node.empty());
  const auto original_node=read_bytes(newest_node);
  write_bytes(newest_node,"corrupt newest candidate node");
  bool rejected=false;
  try {json candidate;newest.cached_chain_metadata(candidate,true,nullptr);}
  catch(const std::exception &) {rejected=true;}
  CHECK(rejected);CHECK(!newest.storage_reader);
  CHECK(older.cached_chain_metadata(metadata,true,nullptr));
  CHECK(metadata.at("tokens")==80);CHECK(metadata.at("prefix_sha256")==digest("older prefix"));
  actual.assign(data.size(),0);older.storage_reader->read_at(0,actual.data(),actual.size());
  CHECK(actual==data);older.storage_reader.reset();
  // A verified older prefix can satisfy an equal/lower requirement. It cannot
  // satisfy a longer known reusable prefix after the newest candidate failed.
  CHECK(prefer_restore(80,40,120));
  CHECK(decide_restore(true,80,80,40).outcome==restore_outcome::restored);
  CHECK(decide_restore(true,100,80,40).fail_closed);
  CHECK(!prefer_restore(80,90,120));
  write_bytes(newest_node,original_node);
  CHECK(newest.cached_chain_metadata(metadata,true,nullptr));newest.storage_reader.reset();
  // Owned fixture cleanup only after all held IO/readers/locks have closed.
  CHECK(fixture.parent_path()==cwd);fs::remove_all(fixture);
  std::printf("auto SSD streaming publisher: %u checks PASS\n",checks);return 0;
 }catch(const std::exception &error){std::fprintf(stderr,"%s; fixture retained: %s\n",error.what(),fixture.u8string().c_str());return 1;}
#endif
}
