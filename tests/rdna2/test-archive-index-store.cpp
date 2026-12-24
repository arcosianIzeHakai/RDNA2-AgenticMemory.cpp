#include "../../tools/server/server-archive-index-store.h"
#include "../../tools/server/server-archive-index-provider.h"
#include "hash/hash.h"
#include "../../src/llama-storage-workspace.h"
#include <sqlite3.h>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <utility>
#include <string>
#include <iomanip>
#include <sstream>
#if defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#else
#include <sys/stat.h>
#endif
namespace fs=std::filesystem; using namespace server_memory_archive; using namespace server_archive_corpus_index; using namespace server_archive_index_store;
static unsigned checks=0;
static unsigned manifest_fixture_serial=1000;
#define CHECK(x) do{++checks;if(!(x)){std::fprintf(stderr,"line %d: %s\n",__LINE__,#x);throw std::runtime_error("archive index store check failed");}}while(0)
static fs::path mkroot(const char*s){auto p=fs::path("D:/Codex/work/RDNA2-16GB-Runtime/.archive-index-store")/(std::string(s)+"-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));fs::create_directories(p);return p;}
struct keep{fs::path p;~keep(){std::fprintf(stderr,"retained: %s\n",p.string().c_str());}};
static draft_scope scope(){return{std::string(64,'1'),std::string(64,'2'),std::string(64,'3')};}
static limits bounds(){limits x;x.page_entries=8;x.resident_budget_bytes=4*1024*1024;x.disk_budget_bytes=UINT64_MAX;return x;}
static bounded_tokenizer tokenizer(){return[](std::string_view s,size_t max,llama_tokens&o,std::string&e){o.clear();if(s.size()>max){e="fixture bound";return false;}for(unsigned char c:s)o.push_back(llama_token(c)+1);e.clear();return true;};}
static std::string append(archive&a,const identity&id,const char*r,const char*k,const char*st,const std::string&key,const std::string&t){std::string sid,e;CHECK(a.append_auxiliary_event(id,id.branch_id,r,k,st,key,json{{"role",r},{"content",t}},sid,e));CHECK(e.empty()&&!sid.empty());return sid;}
static publish_result build(archive&a,const identity&id){return build_and_publish(a,id,id.branch_id,scope(),256,tokenizer(),{},bounds());}
static llama_tokens enc(const std::string&s){llama_tokens v;for(unsigned char c:s)v.push_back(llama_token(c)+1);return v;}
static fs::path dbpath(const fs::path&r,const identity&id){return r/hash_sha256_hex(id.profile_id.data(),id.profile_id.size())/"archive.sqlite";}
struct sql{sqlite3*db=nullptr;explicit sql(const fs::path&p){auto s=p.u8string();CHECK(sqlite3_open_v2(s.c_str(),&db,SQLITE_OPEN_READWRITE|SQLITE_OPEN_FULLMUTEX,nullptr)==SQLITE_OK);}~sql(){if(db)sqlite3_close(db);}void run(const std::string&s){char*m=nullptr;int rc=sqlite3_exec(db,s.c_str(),nullptr,nullptr,&m);if(rc!=SQLITE_OK){std::string e=m?m:sqlite3_errmsg(db);sqlite3_free(m);throw std::runtime_error(e);}}};
static std::string stored_hash(const fs::path&path,const std::string&sid){
    sql d(path);sqlite3_stmt*q=nullptr;
    CHECK(sqlite3_prepare_v2(d.db,"SELECT payload_sha256 FROM events WHERE source_id=?1",-1,&q,nullptr)==SQLITE_OK);
    sqlite3_bind_text(q,1,sid.c_str(),int(sid.size()),SQLITE_TRANSIENT);CHECK(sqlite3_step(q)==SQLITE_ROW);
    const auto*v=sqlite3_column_text(q,0);CHECK(v);std::string out=reinterpret_cast<const char*>(v);sqlite3_finalize(q);return out;
}
static server_memory_archive::source_index_file_identity fixture_file_identity(const fs::path & path) {
    server_memory_archive::source_index_file_identity id;
#if defined(_WIN32)
    HANDLE h=CreateFileW(path.c_str(),FILE_READ_ATTRIBUTES,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_FLAG_OPEN_REPARSE_POINT,nullptr);
    CHECK(h!=INVALID_HANDLE_VALUE);BY_HANDLE_FILE_INFORMATION info{};CHECK(GetFileInformationByHandle(h,&info));CloseHandle(h);
    auto hex64=[](uint64_t v){std::ostringstream s;s<<std::hex<<std::setw(16)<<std::setfill('0')<<v;return s.str();};
    id.volume_id=hex64(info.dwVolumeSerialNumber);id.file_id=hex64((uint64_t(info.nFileIndexHigh)<<32)|info.nFileIndexLow);
#else
    struct stat st{};CHECK(::stat(path.c_str(),&st)==0);id.volume_id=std::to_string(uint64_t(st.st_dev));id.file_id=std::to_string(uint64_t(st.st_ino));
#endif
    return id;
}
static void reject(archive&a,const identity&id,const opened_generation&g,const llama_tokens&p){verified_proposal o;std::string e;CHECK(!draft_from_verified_archive(a,id,id.branch_id,g,p,4,{},o,e));CHECK(!o.found&&!e.empty());CHECK(o.telemetry.outcome==query_outcome::error&&o.telemetry.store_call_us>0);}
static void success_policy(){auto root=mkroot("success");keep k{root};archive a(root/"archive",128*1024*1024,0);identity id{"store-profile","store-chat","main",false};auto sid=append(a,id,"assistant","assistant_output","partial","partial","ARCHIVE-ANCHOR continuation end");append(a,id,"tool","message","failure","failed","FAILED-TOOL-OUTPUT");append(a,id,"tool","message","success","successful-tool","SUCCESS-TOOL-ANCHOR result");auto p=build(a,id);CHECK(p.published&&fs::is_regular_file(p.generation.immutable_file));CHECK(p.generation.counts.indexed_partial_or_failed_sources==2);CHECK(p.generation.counts.indexed_successful_tool_sources==1);std::string e;auto g=open_active(a,id,id.branch_id,scope(),256,4*1024*1024,e);CHECK(g&&e.empty());CHECK(g->metadata().generation_id==p.generation.generation_id);auto prompt=enc("ARCHIVE-ANCHOR");verified_proposal o;CHECK(draft_from_verified_archive(a,id,id.branch_id,*g,prompt,5,{},o,e));CHECK(o.found&&o.current_source.source_id==sid&&o.untrusted_source_status);CHECK(o.telemetry.outcome==query_outcome::match&&o.telemetry.store_call_us>0);CHECK(o.telemetry.index_open_us>0&&o.telemetry.dsi_draft_us>0&&o.telemetry.source_lookup_us>0&&o.telemetry.source_verify_us>0);CHECK(o.telemetry.dsi_resident_budget_bytes==4*1024*1024&&o.telemetry.dsi_page_cache_bytes>0);CHECK(o.telemetry.stream_read_at_calls>0);verified_proposal short_o;CHECK(draft_from_verified_archive(a,id,id.branch_id,*g,prompt,1,{},short_o,e,1000));CHECK(!short_o.found&&e.empty()&&short_o.telemetry.outcome==query_outcome::no_match&&short_o.telemetry.store_call_us>0);verified_proposal tool_out;CHECK(draft_from_verified_archive(a,id,id.branch_id,*g,enc("SUCCESS-TOOL-ANCHOR"),4,{},tool_out,e));CHECK(tool_out.found&&tool_out.untrusted_source_status);append(a,id,"user","message","success","later","later append");auto g2=open_active(a,id,id.branch_id,scope(),256,4*1024*1024,e);CHECK(g2&&g2->metadata().generation_id==p.generation.generation_id);auto provider=server_archive_index_provider::make_provider(a,id,id.branch_id,std::move(g2),e,{},4);CHECK(provider&&e.empty());llama_tokens proposed;size_t matched=0;CHECK(provider->draft(prompt,5,proposed,matched,e));CHECK(!proposed.empty()&&matched>=4&&e.empty());auto wrong=scope();wrong.model_fingerprint=std::string(64,'4');CHECK(!open_active(a,id,id.branch_id,wrong,256,4*1024*1024,e)&&!e.empty());}
static void metadata_fail_closed(){
    auto root=mkroot("metadata");keep k{root};archive a(root/"archive",128*1024*1024,0);
    identity id{"metadata-profile","metadata-chat","main",false};
    auto sid=append(a,id,"user","message","success","src","MATCH-ANCHOR continuation");
    auto p=build(a,id);CHECK(p.published);const auto original=stored_hash(dbpath(root/"archive",id),sid);
    std::string e;auto g=open_active(a,id,id.branch_id,scope(),256,4*1024*1024,e);CHECK(g);
    auto prompt=enc("MATCH-ANCHOR");
    {sql d(dbpath(root/"archive",id));d.run("UPDATE events SET role='runtime' WHERE source_id='"+sid+"'");}
    reject(a,id,*g,prompt);
    {sql d(dbpath(root/"archive",id));d.run("UPDATE events SET role='user',payload_sha256='"+std::string(64,'f')+"' WHERE source_id='"+sid+"'");}
    reject(a,id,*g,prompt);
    {sql d(dbpath(root/"archive",id));d.run("UPDATE events SET payload_sha256='"+original+"' WHERE source_id='"+sid+"'");}
    {sql d(dbpath(root/"archive",id));d.run("DELETE FROM branch_archive_events WHERE source_id='"+sid+"'");}
    reject(a,id,*g,prompt);
}

static void corruption(){auto root=mkroot("blob");keep k{root};archive a(root/"archive",128*1024*1024,0);identity id{"blob-profile","blob-chat","main",false};auto sid=append(a,id,"user","message","success","src","BLOB-ANCHOR continuation");auto p=build(a,id);CHECK(p.published);std::string e;auto g=open_active(a,id,id.branch_id,scope(),256,4*1024*1024,e);CHECK(g);{std::string relative;sqlite3_stmt*q=nullptr;{sql d(dbpath(root/"archive",id));CHECK(sqlite3_prepare_v2(d.db,"SELECT b.relative_path FROM blobs b JOIN events e ON e.blob_sha256=b.sha256 WHERE e.source_id=?1",-1,&q,nullptr)==SQLITE_OK);sqlite3_bind_text(q,1,sid.c_str(),int(sid.size()),SQLITE_TRANSIENT);CHECK(sqlite3_step(q)==SQLITE_ROW);const auto*v=sqlite3_column_text(q,0);CHECK(v);relative=reinterpret_cast<const char*>(v);sqlite3_finalize(q);}const auto blob=dbpath(root/"archive",id).parent_path()/fs::u8path(relative);std::fstream f(blob,std::ios::in|std::ios::out|std::ios::binary);CHECK(bool(f));char b=0;f.read(&b,1);CHECK(bool(f));b^=0x20;f.seekp(0);f.write(&b,1);f.flush();CHECK(bool(f));}reject(a,id,*g,enc("BLOB-ANCHOR"));auto r2=mkroot("merkle");keep k2{r2};archive a2(r2/"archive",128*1024*1024,0);identity id2{"merkle-profile","merkle-chat","main",false};append(a2,id2,"user","message","success","src","MERKLE-ANCHOR continuation");auto p2=build(a2,id2);CHECK(p2.published);{std::fstream f(p2.generation.immutable_file,std::ios::in|std::ios::out|std::ios::binary);CHECK(bool(f));char b=0;f.read(&b,1);CHECK(bool(f));b^=0x20;f.seekp(0);f.write(&b,1);f.flush();CHECK(bool(f));}CHECK(!open_active(a2,id2,id2.branch_id,scope(),256,4*1024*1024,e)&&!e.empty());}
template<class Mutate>
static void republish_manifest(archive&a,const identity&id,const json&baseline,Mutate mutate){
    const auto owner=owner_key_sha256(id,id.branch_id,scope(),256);std::string generation,error;
    json m=baseline;mutate(m);
    
    static constexpr char digits[]="0123456789abcdef";
    std::string fixture_file_id(32,'0');unsigned value=manifest_fixture_serial++;
    for(size_t i=0;i<8;++i){fixture_file_id[31-i]=digits[value&15];value>>=4;}
    m["file_id"]=fixture_file_id;
    const auto profile=hash_sha256_hex(id.profile_id.data(),id.profile_id.size());
    const auto owner_dir=fs::absolute(a.root()).lexically_normal()/profile/"corpus-index"/owner;
    const auto original_file=owner_dir/(baseline.at("file_id").get<std::string>()+".sdeflate");
    const auto fixture_file=owner_dir/(fixture_file_id+".sdeflate");
    fs::copy_file(original_file,fixture_file,fs::copy_options::none);
    // Remove only this synthetic fixture's pointer so the public API can
    // compute a valid envelope for each independently malformed payload.
    {sql d(dbpath(a.root(),id));d.run("DELETE FROM source_index_manifests WHERE owner_key_sha256='"+owner+"'");}
    CHECK(a.begin_source_index_build(id,id.branch_id,owner,fixture_file_id,error));
    CHECK(error.empty());
    CHECK(a.record_source_index_file_ready(id,id.branch_id,owner,fixture_file_id,{},
        fixture_file_identity(fixture_file),fs::file_size(fixture_file),error));
    CHECK(error.empty());
    auto scan=a.open_source_scan(id,id.branch_id,error);CHECK(scan);
    bool done=false;do{std::vector<source_metadata> page;CHECK(scan->next(128,page,done,error));}while(!done);
    CHECK(a.publish_source_index_manifest(*scan,owner,m.at("catalog_sha256").get<std::string>(),m.dump(),generation,error));
}
static void manifest_integer_tampering(){
    auto root=mkroot("manifest");keep k{root};archive a(root/"archive",128*1024*1024,0);
    identity id{"manifest-profile","manifest-chat","main",false};
    append(a,id,"user","message","success","src","MANIFEST-ANCHOR continuation");CHECK(build(a,id).published);
    std::string error,payload,generation;
    const auto owner=owner_key_sha256(id,id.branch_id,scope(),256);
    CHECK(a.get_source_index_manifest(id,id.branch_id,owner,payload,generation,error));
    const json baseline=json::parse(payload);
    auto must_fail=[&](const char *reason){CHECK(!open_active(a,id,id.branch_id,scope(),256,4*1024*1024,error));CHECK(error.find(reason)!=std::string::npos);};
    republish_manifest(a,id,baseline,[](json&){});
    { auto positive=open_active(a,id,id.branch_id,scope(),256,4*1024*1024,error);CHECK(positive&&error.empty()); }
    republish_manifest(a,id,baseline,[](json&m){m["counts"]["scanned_sources"]=1;m["counts"]["indexed_sources"]=UINT64_MAX;m["counts"]["excluded_derived_sources"]=2;});must_fail("policy counts");
    republish_manifest(a,id,baseline,[](json&m){m["index_descriptor"]["n_vocab"]=uint64_t(256)+(uint64_t(1)<<32);});must_fail("uint32");
    republish_manifest(a,id,baseline,[](json&m){m["stream_descriptor"]["format_version"]=uint64_t(1)+(uint64_t(1)<<32);});must_fail("uint32");
    republish_manifest(a,id,baseline,[](json&m){m["counts"]["indexed_sources"]=-1;});must_fail("negative");
}
static void quota_preflight(){
    auto root=mkroot("quota");keep k{root};
    identity id{"quota-profile","quota-chat","main",false};
    archive seed(root/"archive",128*1024*1024,0);
    append(seed,id,"user","message","success","seed","existing archive profile");
    archive constrained(root/"archive",1,0);
    uint64_t left=0;std::string e;
    CHECK(constrained.source_index_admission_remaining(id,left,e)&&left==0);
    auto p=build(constrained,id);CHECK(!p.published&&!p.error.empty());
    auto owner=fs::absolute(constrained.root()).lexically_normal()/hash_sha256_hex(id.profile_id.data(),id.profile_id.size())/"corpus-index"/owner_key_sha256(id,id.branch_id,scope(),256);
    CHECK(!fs::exists(owner));
    // Zero quota means unlimited (deferred to physical disk free space).
    archive zero(root/"archive",0,0);
    uint64_t zero_left=0;
    CHECK(zero.source_index_admission_remaining(id,zero_left,e)&&zero_left>0);
    CHECK(build(zero,id).published);
}
static void workspace_lifecycle(){
    auto root=mkroot("workspace");keep k{root};archive a(root/"archive",128*1024*1024,0);
    identity id{"workspace-profile","workspace-chat","main",false};
    append(a,id,"user","message","success","src","WORKSPACE-ANCHOR continuation tokens");
    auto p=build(a,id);CHECK(p.published);std::string e;
    auto & workspace=llama_storage::shared_workspace();
    const auto before_open=workspace.snapshot();CHECK(before_open.reserved_bytes<before_open.limit_bytes);
    auto g=open_active(a,id,id.branch_id,scope(),256,4*1024*1024,e);CHECK(g&&e.empty());
    const auto after_open=workspace.snapshot();CHECK(after_open.reserved_bytes<=before_open.reserved_bytes);
    verified_proposal telemetry_check;
    CHECK(draft_from_verified_archive(a,id,id.branch_id,*g,enc("WORKSPACE-ANCHOR"),4,{},telemetry_check,e));
    CHECK(telemetry_check.found&&telemetry_check.telemetry.outcome==query_outcome::match);
    CHECK(telemetry_check.telemetry.store_call_us>0&&telemetry_check.telemetry.index_open_us>0&&
            telemetry_check.telemetry.dsi_draft_us>0&&telemetry_check.telemetry.source_lookup_us>0&&
            telemetry_check.telemetry.source_verify_us>0);
    CHECK(telemetry_check.telemetry.dsi_resident_budget_bytes==4*1024*1024&&
            telemetry_check.telemetry.dsi_page_cache_bytes>0&&telemetry_check.telemetry.stream_read_at_calls>0);
    CHECK(workspace.snapshot().reserved_bytes<=after_open.reserved_bytes);
#if defined(_WIN32)
    std::fstream immutable_write(g->metadata().immutable_file,std::ios::in|std::ios::out|std::ios::binary);
    CHECK(!immutable_write);
#endif
    llama_storage::workspace_ticket injected;unsigned cancel_calls=0;
    auto cancel=[&](){
        ++cancel_calls;
        if(cancel_calls==2){const auto now=workspace.snapshot();injected=workspace.try_acquire(now.limit_bytes-now.reserved_bytes);}
        return false;
    };
    auto provider=server_archive_index_provider::make_provider(a,id,id.branch_id,std::move(g),e,cancel,4);
    CHECK(provider&&e.empty());
    const auto stats=workspace.snapshot();CHECK(stats.reserved_bytes<=after_open.reserved_bytes&&stats.reserved_bytes<stats.limit_bytes);
    llama_tokens tokens;size_t matched=0;
    CHECK(provider->draft_status(enc("WORKSPACE-ANCHOR"),4,tokens,matched,e)==common_archive_suffix_draft_status::temporarily_unavailable);
    CHECK(tokens.empty()&&matched==0&&e.empty());
    CHECK(injected&&injected.bytes()==stats.limit_bytes-stats.reserved_bytes);
    CHECK(workspace.snapshot().reserved_bytes<=stats.limit_bytes);
    injected.reset();
    const auto after_deferral=workspace.snapshot();CHECK(after_deferral.reserved_bytes<=stats.reserved_bytes);
    CHECK(provider->draft_status(enc("WORKSPACE-ANCHOR"),4,tokens,matched,e)==common_archive_suffix_draft_status::match);
    CHECK(!tokens.empty()&&matched>=4&&e.empty());
    CHECK(workspace.snapshot().reserved_bytes<=after_deferral.reserved_bytes);
}
static void generation_lease_retirement(){
    auto root=mkroot("retirement");keep k{root};archive a(root/"archive",128*1024*1024,0);
    identity id{"retirement-profile","retirement-chat","main",false};
    append(a,id,"user","message","success","first","RETIREMENT-ANCHOR first generation");
    auto first=build(a,id);CHECK(first.published&&fs::exists(first.generation.immutable_file));
    std::string error;auto opened=open_active(a,id,id.branch_id,scope(),256,4*1024*1024,error);CHECK(opened&&error.empty());
    append(a,id,"assistant","assistant_output","completed","second","advance archived corpus");
    auto second=build(a,id);CHECK(second.published&&second.generation.generation_id!=first.generation.generation_id);
    CHECK(fs::exists(first.generation.immutable_file)); // automatic retirement respects a live lease
    opened.reset();
    const auto retired=retire_unreferenced_generations(a,id);
#if defined(_WIN32)
    CHECK(retired.removed==1&&!fs::exists(first.generation.immutable_file));
    auto active=open_active(a,id,id.branch_id,scope(),256,4*1024*1024,error);CHECK(active&&error.empty());
#else
    CHECK(retired.removed==0&&fs::exists(first.generation.immutable_file)); // unsupported unlink is fail-closed
#endif
}
int main(){try{success_policy();metadata_fail_closed();corruption();manifest_integer_tampering();quota_preflight();workspace_lifecycle();generation_lease_retirement();std::fprintf(stderr,"archive index store checks: %u\n",checks);return 0;}catch(const std::exception&e){std::fprintf(stderr,"archive index store failed: %s\n",e.what());return 1;}}
