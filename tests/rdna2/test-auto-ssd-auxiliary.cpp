#include "server-auto-ssd.h"
#include <iostream>
using namespace server_auto_ssd;
static unsigned checks=0;
#define CHECK(x) do {++checks;if(!(x))throw std::runtime_error(#x);}while(false)
template<class F>static void rejects(F f){bool rejected=false;try{f();}catch(const std::exception&){rejected=true;}CHECK(rejected);}
static void write(const fs::path&p,const std::string&s){std::ofstream f(p,std::ios::binary|std::ios::trunc);f.write(s.data(),std::streamsize(s.size()));if(!f)throw std::runtime_error("fixture write");}
int main(int argc,char**argv){try{
#if !defined(_WIN32)
 throw std::runtime_error("Windows native SSD generation test");
#else
 CHECK(process_ram_limit==0ull);
 CHECK(stream_workspace==96ull*1024*1024);CHECK(ram_reserve==512ull*1024*1024);
 constexpr uint64_t opt_in_ceiling=14000000000ull;
 CHECK(admit(1,0,UINT64_MAX)); // unlocked default (0 = uncapped/no floor)
 CHECK(post_save_admit(0,UINT64_MAX));
 const auto sufficient_free=ram_reserve+stream_workspace;
 CHECK(admit(1,sufficient_free,11000000000ull,opt_in_ceiling,ram_reserve));
 CHECK(admit(1,sufficient_free,opt_in_ceiling-stream_workspace,opt_in_ceiling,ram_reserve));
 CHECK(!admit(1,sufficient_free,opt_in_ceiling-stream_workspace+1,opt_in_ceiling,ram_reserve));
 CHECK(!admit(1,sufficient_free-1,11000000000ull,opt_in_ceiling,ram_reserve));
 CHECK(post_save_admit(ram_reserve,opt_in_ceiling,opt_in_ceiling,ram_reserve));
 CHECK(!post_save_admit(ram_reserve,opt_in_ceiling+1,opt_in_ceiling,ram_reserve));
 // 1124 - auto-SSD restore suppression used to isolate the RAM prompt cache
 // for the residency A/B. Default behavior is unchanged.
 CHECK(restore_enabled_from_env(nullptr));
 CHECK(restore_enabled_from_env(""));
 CHECK(restore_enabled_from_env("1"));
 CHECK(!restore_enabled_from_env("0"));
 CHECK(!restore_enabled_from_env("false"));
 CHECK(!restore_enabled_from_env("off"));
 CHECK(!restore_enabled_from_env("no"));
 CHECK(argc==2);const auto base=fs::absolute(fs::u8path(argv[1]));CHECK(base.root_name().u8string()=="D:");CHECK(!fs::exists(base));fs::create_directories(base);
 const auto model=base/"model.gguf",table=base/"table.gguf_file";write(model,"GGUF"+std::string(24,'m'));std::string payload(256*1024,'x');payload.replace(0,4,"GGUF");write(table,payload);
 const auto get=[&](const fs::path&p,int lazy=1){std::vector<std::string>paths{model.u8string(),p.u8string()};return auxiliary_inputs::prepare(paths,lazy);};
 auto first=get(table);CHECK(first);first->validate();const auto expected=first->manifest;
 json identity={{"model_id","test.gguf"}};const auto nonple=identity.dump();bind_auxiliary(identity,{},false);CHECK(identity.dump()==nonple);
 bind_auxiliary(identity,first,false);CHECK(identity.at("auxiliary_inputs")==expected);bind_auxiliary(identity,first,true);
 // Exercise the actual policy configure path with a native empty/default policy,
 // injected tiny runtime modules, and no external client policy identity.
 const auto cache=base/"cache";fs::create_directories(cache);const auto policy_file=base/"default-policy.json";
 json default_policy={{"schema",4},{"prefix_mode",prefix_mode},{"cache_dir",canonical(cache.u8string())},{"max_file_bytes",max_file_limit},{"max_model_bytes",max_model_limit},{"reserve_ram_bytes",ram_reserve},{"entries",json::array()}};
 {std::ofstream f(policy_file);f<<default_policy.dump();}
 const auto resolver=[&](const std::string&name){const auto p=base/name;if(!fs::exists(p))write(p,"fixture-module-"+name);return p.u8string();};
 std::string reason;policy generated;CHECK(generated.configure(policy_file.u8string(),model.u8string(),"",json::object(),json::object(),reason,resolver,first));CHECK(generated.identity.at("auxiliary_inputs")==expected);
 policy plain;CHECK(plain.configure(policy_file.u8string(),model.u8string(),"",json::object(),json::object(),reason,resolver));CHECK(!plain.identity.contains("auxiliary_inputs"));
 // 1159/1164/1165 - the environment lock covers the decode/spec configuration:
 // a snapshot written under another spec setting gets a different fingerprint
 // and its metadata is refused instead of being reused silently.
 {
  policy spec_a;spec_a.environment_extras["speculative"]="config-a";CHECK(spec_a.configure(policy_file.u8string(),model.u8string(),"",json::object(),json::object(),reason,resolver));
  policy spec_b;spec_b.environment_extras["speculative"]="config-b";CHECK(spec_b.configure(policy_file.u8string(),model.u8string(),"",json::object(),json::object(),reason,resolver));
  CHECK(spec_a.environment_lock_key!=spec_b.environment_lock_key);
  CHECK(spec_a.fingerprint!=spec_b.fingerprint);
  json forged={{"schema",4},{"prefix_mode",prefix_mode},{"kind","setup"},{"model_id",spec_a.model_id},
   {"fingerprint",spec_a.fingerprint},{"environment_lock",spec_b.environment_lock_key},{"tokens",1}};
  {std::ofstream f(spec_a.manifest);f<<forged.dump();}
  json meta;std::string restore_reason;
  CHECK(!spec_a.cached_metadata(meta,restore_reason));
  CHECK(restore_reason.find("snapshot header mismatch")!=std::string::npos);
  forged["environment_lock"]=spec_a.environment_lock_key;
  {std::ofstream f(spec_a.manifest);f<<forged.dump();}
  CHECK(!spec_a.cached_metadata(meta,restore_reason));
  CHECK(restore_reason.find("snapshot header mismatch")==std::string::npos);
  spec_a.auxiliary.reset();spec_b.auxiliary.reset();
 }
 // 1134/1153 - fail closed on a missing environment lock: an old-format
 // snapshot without the field is refused whenever an adapter is active, and
 // stays compatible with the unadapted runtime (byte-identical identity).
 {
  policy adapted;adapted.environment_adapters={"D:/models/head.gguf@1"};CHECK(adapted.configure(policy_file.u8string(),model.u8string(),"",json::object(),json::object(),reason,resolver));
  policy unadapted;CHECK(unadapted.configure(policy_file.u8string(),model.u8string(),"",json::object(),json::object(),reason,resolver));
  CHECK(adapted.environment_lock_required());
  CHECK(!unadapted.environment_lock_required());
  json legacy_meta={{"schema",4},{"prefix_mode",prefix_mode},{"kind","setup"},{"model_id",adapted.model_id},
   {"fingerprint",adapted.fingerprint},{"tokens",1}};
  {std::ofstream f(adapted.manifest);f<<legacy_meta.dump();}
  json meta;std::string restore_reason;
  CHECK(!adapted.cached_metadata(meta,restore_reason));
  CHECK(restore_reason.find("snapshot header mismatch")!=std::string::npos);
  legacy_meta["model_id"]=unadapted.model_id;legacy_meta["fingerprint"]=unadapted.fingerprint;
  {std::ofstream f(unadapted.manifest);f<<legacy_meta.dump();}
  CHECK(!unadapted.cached_metadata(meta,restore_reason));
  CHECK(restore_reason.find("snapshot header mismatch")==std::string::npos);
  adapted.auxiliary.reset();unadapted.auxiliary.reset();
 }
 // 1159 - an a-lora scale change or a persona change is a different adapter
 // stack: the environment identity changes, so an old snapshot's lock is a
 // validated miss (never a restore). The server retires the identity when the
 // live stack differs from the configured one (environment_changed).
 {
  policy scaled_a;scaled_a.environment_adapters={"D:/models/head.gguf@1"};
  CHECK(scaled_a.configure(policy_file.u8string(),model.u8string(),"",json::object(),json::object(),reason,resolver));
  policy scaled_b;scaled_b.environment_adapters={"D:/models/head.gguf@0.5"};
  CHECK(scaled_b.configure(policy_file.u8string(),model.u8string(),"",json::object(),json::object(),reason,resolver));
  CHECK(scaled_a.environment_lock_key!=scaled_b.environment_lock_key);
  CHECK(scaled_a.fingerprint!=scaled_b.fingerprint);
  CHECK(scaled_b.environment_changed(scaled_a.environment_adapters,scaled_a.steering_generation));
  CHECK(!scaled_b.environment_changed(scaled_b.environment_adapters,scaled_b.steering_generation));
  // A persona stack change is the same kind of identity change.
  CHECK(scaled_b.environment_changed({"persona-a@1","persona-b@1"},scaled_b.steering_generation));
  // Steering participates in the lock and is recorded in the manifest.
  policy steered;steered.steering_generation="generation-1";
  CHECK(steered.configure(policy_file.u8string(),model.u8string(),"",json::object(),json::object(),reason,resolver));
  CHECK(steered.environment_lock_key!=scaled_b.environment_lock_key);
  CHECK(steered.environment_lock_required());
  CHECK(steered.environment_manifest.extras.at("steering_generation")=="generation-1");
  CHECK(steered.environment_changed(steered.environment_adapters,"generation-2"));
  CHECK(!steered.environment_changed(steered.environment_adapters,"generation-1"));
  // The old stack's snapshot is refused by the lock check, not by a payload
  // error: same model/kind/fingerprint, only the environment differs.
  json old_meta={{"schema",4},{"prefix_mode",prefix_mode},{"kind","setup"},{"model_id",scaled_b.model_id},
   {"fingerprint",scaled_b.fingerprint},{"environment_lock",scaled_a.environment_lock_key},{"tokens",1}};
  {std::ofstream f(scaled_b.manifest);f<<old_meta.dump();}
  json meta;std::string restore_reason;
  CHECK(!scaled_b.cached_metadata(meta,restore_reason));
  CHECK(restore_reason.find("snapshot header mismatch")!=std::string::npos);
  CHECK(scaled_b.environment_lock_mismatch(old_meta));
  CHECK(!scaled_a.environment_lock_mismatch(old_meta));
  old_meta["environment_lock"]=scaled_b.environment_lock_key;
  {std::ofstream f(scaled_b.manifest);f<<old_meta.dump();}
  CHECK(!scaled_b.cached_metadata(meta,restore_reason));
  CHECK(restore_reason.find("snapshot header mismatch")==std::string::npos);
 }
 auto supplied=default_policy;auto old_identity=generated.identity;old_identity.erase("auxiliary_inputs");supplied["entries"].push_back({{"model_id",generated.model_id},{"identity",old_identity},{"fingerprint",digest(old_identity.dump())}});
 {std::ofstream f(policy_file);f<<supplied.dump();}policy old;CHECK(!old.configure(policy_file.u8string(),model.u8string(),"",json::object(),json::object(),reason,resolver,first));CHECK(reason.find("external shard identity")!=std::string::npos);
 // Release every copied policy before the mutation tests below.
 generated.auxiliary.reset();plain.auxiliary.reset();old.auxiliary.reset();
 json legacy={{"model_id","test.gguf"}};rejects([&]{bind_auxiliary(legacy,first,true);});rejects([&]{bind_auxiliary(identity,{},true);});
 // Copied native policies retain the generation pin. A live writer must fail,
 // even when the original worker reference is released.
 policy copy;copy.auxiliary=first;first.reset();HANDLE w=CreateFileW(table.c_str(),GENERIC_WRITE,FILE_SHARE_READ,nullptr,OPEN_EXISTING,0,nullptr);CHECK(w==INVALID_HANDLE_VALUE);
 copy.auxiliary.reset();auto restart=get(table);CHECK(restart->manifest==expected);restart.reset();
 // Change only a byte beyond the old GGUF header region, retaining length and
 // timestamp. Full-content hashing must still reject the prior fingerprint.
 const auto time=fs::last_write_time(table);payload.back()='y';write(table,payload);fs::last_write_time(table,time);auto changed=get(table);CHECK(changed->manifest.at("files").at(0).at("sha256")!=expected.at("files").at(0).at("sha256"));rejects([&]{bind_auxiliary(identity,changed,true);});changed.reset();
 // Equivalent bytes at a different explicit path are a different dependency.
 const auto other=base/"other.gguf_file";write(other,payload);auto moved=get(other);CHECK(moved->manifest.at("files").at(0).at("path")!=expected.at("files").at(0).at("path"));rejects([&]{bind_auxiliary(identity,moved,true);});moved.reset();
 // Same pathname replaced by a pre-existing distinct generation is rejected.
 const auto before=get(table)->manifest;fs::remove(table);fs::rename(other,table);auto replaced=get(table);CHECK(replaced->manifest!=before);replaced.reset();
 auto mode1=get(table,1),mode2=get(table,2);CHECK(mode1->manifest!=mode2->manifest);mode1.reset();mode2.reset();
 // Repeated CLI shard inputs are deduplicated just as common_params_model::get_paths.
 std::vector<std::string>dup{model.u8string(),table.u8string(),table.u8string()};auto dedup=auxiliary_inputs::prepare(dup,1);CHECK(dedup->manifest.at("files").size()==1);dedup.reset();
 // A draft head is a separate input role; spec-only changes invalidate too.
 const auto head=base/"mtp.gguf_file";write(head,"GGUF"+std::string(128,'d'));
 std::vector<std::string>union_paths{model.u8string(),table.u8string(),head.u8string()};
 json spec1={{"types",{3}},{"target_external_count",1},{"draft_file_count",1},{"draft",{{"n_max",3},{"cache_type_k",8}}}};
 auto with_head=auxiliary_inputs::prepare(union_paths,1,spec1);CHECK(with_head->manifest.at("files").size()==2);json with_identity=json::object();bind_auxiliary(with_identity,with_head,false);
 auto spec2=spec1;spec2["draft"]["n_max"]=4;auto other_spec=auxiliary_inputs::prepare(union_paths,1,spec2);rejects([&]{bind_auxiliary(with_identity,other_spec,true);});with_head.reset();other_spec.reset();
 write(head,"GGUF"+std::string(128,'e'));auto changed_head=auxiliary_inputs::prepare(union_paths,1,spec1);rejects([&]{bind_auxiliary(with_identity,changed_head,true);});changed_head.reset();
 std::vector<std::string>no_head{model.u8string()};auto ngram=auxiliary_inputs::prepare(no_head,1,json{{"types",{11}},{"n_match",24}});CHECK(ngram && ngram->manifest.at("files").empty());
 // Streamed SDFT framing round-trips without retaining a whole native draft
 // file in a byte vector, and refuses truncated/oversized metadata.
 const auto native=base/"native-draft.bin",snapshot=base/"snapshot.bin";
 write(native,std::string(200000,'d'));write(snapshot,"target-prefix");
 const std::vector<uint8_t>spec_bytes{1,2,3,4};
 const auto appended=append_draft_file(snapshot,native,spec_bytes);CHECK(appended==24+200000+spec_bytes.size());
 fs::path extracted;
 {auto parsed=read_draft_file(snapshot,13);CHECK(parsed.native);CHECK(parsed.spec==spec_bytes);CHECK(fs::file_size(parsed.native->path)==200000);CHECK(sha_file(parsed.native->path)==sha_file(native));extracted=parsed.native->path;}
 CHECK(!fs::exists(extracted));CHECK(fs::exists(native));CHECK(fs::exists(snapshot));
 const auto truncated=base/"truncated.bin";fs::copy_file(snapshot,truncated);fs::resize_file(truncated,fs::file_size(truncated)-1);rejects([&]{(void)read_draft_file(truncated,13);});
 rejects([&]{(void)read_draft_file(snapshot,fs::file_size(snapshot)+1);});
 const auto empty_epoch=base/"ngram-epoch.bin";write(empty_epoch,"target-prefix");
 CHECK(append_draft_file(empty_epoch,fs::path(),{})==24);
 {auto parsed=read_draft_file(empty_epoch,13);CHECK(!parsed.native);CHECK(parsed.spec.empty());CHECK(parsed.bytes==24);}
 // Leave this explicitly owned fixture as evidence; no recursive removal.
 std::cout<<"PASS assertions="<<checks<<" no_GPU=true fixture="<<base.u8string()<<"\n";return 0;
#endif
 }catch(const std::exception&e){std::cerr<<"FAIL "<<e.what()<<"\n";return 1;}}
