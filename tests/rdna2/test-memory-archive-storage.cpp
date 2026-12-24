// D-fixture CPU archive I/O tests. No installed application DBs, models or GPU.
#include "server-memory-archive.h"
#include "server-archive-read-admission.h"
#include "server-flight-recorder.h"
#include "llama-storage-workspace.h"
#include "hash/hash.h"
#include "miniz.h"
#include "sqlite3.h"
#include <array>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <future>
#include <stdexcept>
#include <string>
#include <thread>
namespace fs=std::filesystem;
using server_memory_archive::json;
namespace server_memory_archive::test_support {
void set_archive_quota_walk_failure(bool fail);
}
static unsigned checks=0;
#define CHECK(x) do{++checks;if(!(x)){std::fprintf(stderr,"line%d: %s\n",__LINE__,#x);throw std::runtime_error("check failed");}}while(0)
struct database {
    sqlite3 * value=nullptr;
    explicit database(const fs::path & p){if(sqlite3_open(p.u8string().c_str(),&value)!=SQLITE_OK)throw std::runtime_error("fixture DB open");}
    ~database(){if(value)sqlite3_close(value);}
    void exec(const char * sql){char * error=nullptr;int c=sqlite3_exec(value,sql,nullptr,nullptr,&error);std::string e=error?error:"";sqlite3_free(error);if(c!=SQLITE_OK)throw std::runtime_error("fixture SQL: "+e);}
    int64_t number(const char * sql){sqlite3_stmt * q=nullptr;CHECK(sqlite3_prepare_v2(value,sql,-1,&q,nullptr)==SQLITE_OK);CHECK(sqlite3_step(q)==SQLITE_ROW);auto n=sqlite3_column_int64(q,0);sqlite3_finalize(q);return n;}
};
struct blob_record {std::string hash,relative,metadata;uint64_t raw=0,physical=0;int64_t format=0;};
static blob_record record(database & db,const std::string & source) {
    sqlite3_stmt * q=nullptr;CHECK(sqlite3_prepare_v2(db.value,"SELECT b.sha256,b.relative_path,b.raw_bytes,b.compressed_bytes,b.storage_format,b.storage_metadata FROM events e JOIN blobs b ON b.sha256=e.blob_sha256 WHERE e.source_id=?1",-1,&q,nullptr)==SQLITE_OK);
    sqlite3_bind_text(q,1,source.c_str(),-1,SQLITE_TRANSIENT);CHECK(sqlite3_step(q)==SQLITE_ROW);
    blob_record b;b.hash=reinterpret_cast<const char *>(sqlite3_column_text(q,0));b.relative=reinterpret_cast<const char *>(sqlite3_column_text(q,1));b.raw=static_cast<uint64_t>(sqlite3_column_int64(q,2));b.physical=static_cast<uint64_t>(sqlite3_column_int64(q,3));b.format=sqlite3_column_int64(q,4);b.metadata=reinterpret_cast<const char *>(sqlite3_column_text(q,5));sqlite3_finalize(q);return b;
}
static void metadata(database & db,const std::string & hash,const std::string & text,int64_t format=1) {
    sqlite3_stmt * q=nullptr;CHECK(sqlite3_prepare_v2(db.value,"UPDATE blobs SET storage_metadata=?1,storage_format=?2 WHERE sha256=?3",-1,&q,nullptr)==SQLITE_OK);
    sqlite3_bind_text(q,1,text.c_str(),-1,SQLITE_TRANSIENT);sqlite3_bind_int64(q,2,format);sqlite3_bind_text(q,3,hash.c_str(),-1,SQLITE_TRANSIENT);CHECK(sqlite3_step(q)==SQLITE_DONE);sqlite3_finalize(q);
}
static void raw_size(database & db,const std::string & hash,uint64_t bytes) {
    sqlite3_stmt * q=nullptr;CHECK(sqlite3_prepare_v2(db.value,"UPDATE blobs SET raw_bytes=?1 WHERE sha256=?2",-1,&q,nullptr)==SQLITE_OK);
    sqlite3_bind_int64(q,1,static_cast<sqlite3_int64>(bytes));sqlite3_bind_text(q,2,hash.c_str(),-1,SQLITE_TRANSIENT);CHECK(sqlite3_step(q)==SQLITE_DONE);sqlite3_finalize(q);
}
static std::string noisy(size_t size) {
    std::string out(size,'x');uint32_t value=0x641beef;
    for(char & c:out){value^=value<<13;value^=value>>17;value^=value<<5;c=static_cast<char>(' '+value%95);}
    return out;
}
static void refused_without_payload_change(server_memory_archive::archive & archive,
        const server_memory_archive::identity & id,const std::string & source) {
    std::string error;json result={{"sentinel","unchanged"}};const auto before=result.dump();
    CHECK(!archive.get_json(id,"main",source,result,error));CHECK(!error.empty());CHECK(result.dump()==before);
}
static void legacy_fixture(const fs::path & root) {
    const server_memory_archive::identity id{"legacy-profile","legacy-chat","main"};
    const std::string profile_hash=hash_sha256_hex(id.profile_id.data(),id.profile_id.size());const auto profile=root/profile_hash;
    fs::create_directories(profile);const json message={{"role","user"},{"content","Existing legacy deflate content remains ordinary raw SHA."}};
    const std::string raw=message.dump(),hash=hash_sha256_hex(raw.data(),raw.size());
    const auto relative=fs::path("blobs")/hash.substr(0,2)/(hash+".deflate");fs::create_directories((profile/relative).parent_path());
    std::array<unsigned char,4096> compressed{};mz_ulong bytes=compressed.size();CHECK(mz_compress2(compressed.data(),&bytes,reinterpret_cast<const unsigned char *>(raw.data()),static_cast<mz_ulong>(raw.size()),MZ_BEST_SPEED)==MZ_OK);
    {std::ofstream out(profile/relative,std::ios::binary);out.write(reinterpret_cast<const char *>(compressed.data()),bytes);CHECK(bool(out));}
    const std::string source="legacy-source-id-preserved";
    {
        database db(profile/"archive.sqlite");
        db.exec("CREATE TABLE blobs(sha256 TEXT PRIMARY KEY,relative_path TEXT NOT NULL,raw_bytes INTEGER NOT NULL,compressed_bytes INTEGER NOT NULL);CREATE TABLE branches(conversation_id TEXT NOT NULL,branch_id TEXT NOT NULL,parent_branch_id TEXT,fork_seq INTEGER NOT NULL DEFAULT 0,created_ms INTEGER NOT NULL,last_active_ms INTEGER NOT NULL DEFAULT 0,PRIMARY KEY(conversation_id,branch_id));");
        // Use explicit source IDs/links from the legacy journal, not an imported
        // new-format blob or an automatic rewrite of an existing generation.
        db.exec("CREATE TABLE events(source_id TEXT PRIMARY KEY,payload_sha256 TEXT NOT NULL,blob_sha256 TEXT NOT NULL,role TEXT NOT NULL,kind TEXT NOT NULL,status TEXT NOT NULL,text TEXT NOT NULL,created_ms INTEGER NOT NULL,payload_schema_version INTEGER NOT NULL DEFAULT 1);CREATE TABLE branch_events(conversation_id TEXT NOT NULL,branch_id TEXT NOT NULL,seq INTEGER NOT NULL,source_id TEXT NOT NULL,PRIMARY KEY(conversation_id,branch_id,seq));INSERT INTO branches VALUES('legacy-chat','main',NULL,0,0,0);");
        sqlite3_stmt * q=nullptr;CHECK(sqlite3_prepare_v2(db.value,"INSERT INTO blobs VALUES(?1,?2,?3,?4)",-1,&q,nullptr)==SQLITE_OK);sqlite3_bind_text(q,1,hash.c_str(),-1,SQLITE_TRANSIENT);const auto rel=relative.generic_u8string();sqlite3_bind_text(q,2,rel.c_str(),-1,SQLITE_TRANSIENT);sqlite3_bind_int64(q,3,raw.size());sqlite3_bind_int64(q,4,bytes);CHECK(sqlite3_step(q)==SQLITE_DONE);sqlite3_finalize(q);
        CHECK(sqlite3_prepare_v2(db.value,"INSERT INTO events VALUES(?1,?2,?2,'user','message','unknown','legacy searchable',0,1)",-1,&q,nullptr)==SQLITE_OK);sqlite3_bind_text(q,1,source.c_str(),-1,SQLITE_TRANSIENT);sqlite3_bind_text(q,2,hash.c_str(),-1,SQLITE_TRANSIENT);CHECK(sqlite3_step(q)==SQLITE_DONE);sqlite3_finalize(q);
        db.exec("INSERT INTO branch_events VALUES('legacy-chat','main',0,'legacy-source-id-preserved');");
    }
    const auto before_size=fs::file_size(profile/relative);const auto before_time=fs::last_write_time(profile/relative);
    server_memory_archive::archive archive(root,8*1024*1024,0);json restored;std::string error;
    CHECK(archive.get_json(id,"main",source,restored,error));CHECK(restored.dump()==raw);CHECK(error.empty());
    CHECK(fs::file_size(profile/relative)==before_size);CHECK(fs::last_write_time(profile/relative)==before_time);
    database db(profile/"archive.sqlite");const auto b=record(db,source);CHECK(b.format==0);CHECK(b.metadata.empty());CHECK(b.hash==hash);CHECK(b.relative==relative.generic_u8string());
}
int main() {
#if !defined(_WIN32)
    std::puts("Native CNG storage engine qualification is Windows-only");return 77;
#else
    const auto cwd=fs::absolute(fs::current_path());if(cwd.root_name()!=L"D:"){std::fputs("Test fixture must be on D:\n",stderr);return 1;}
    const auto root=cwd/("archive-storage-fixture-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    bool owned=false;
    try {
        CHECK(root.parent_path()==cwd);CHECK(!fs::exists(root));
        CHECK(fs::create_directory(root));owned=true;
        const server_memory_archive::identity id{"stream-profile","stream-chat","main"};
        server_memory_archive::archive archive(root,32*1024*1024,0);
        const json message={{"role","user"},{"content","Small committed archive entry."}};
        const json tool={{"role","tool"},{"tool_call_id","fixture-call"},{"content",noisy(2*1024*1024)}};
        auto capture=archive.capture_messages(id,json::array({message,tool}));CHECK(capture.error.empty());CHECK(capture.source_ids.size()==2);
        const auto profile=root/hash_sha256_hex(id.profile_id.data(),id.profile_id.size());
        database db(profile/"archive.sqlite");const auto small=record(db,capture.source_ids[0]);const auto large=record(db,capture.source_ids[1]);
        CHECK(small.format==1);CHECK(large.format==1);CHECK(!small.metadata.empty());CHECK(!large.metadata.empty());
        CHECK(small.hash==hash_sha256_hex(message.dump().data(),message.dump().size()));
        CHECK(small.physical==fs::file_size(profile/fs::u8path(small.relative)));CHECK(small.physical<1024*1024);
        const auto descriptor=json::parse(large.metadata);CHECK(descriptor.at("root").get<std::string>()!=large.hash);
        json out;std::string error;CHECK(archive.get_json(id,"main",capture.source_ids[1],out,error));CHECK(out.dump()==tool.dump());
        // A source ID from one profile must not resolve in another profile,
        // even when the conversation and branch names match.
        auto other_profile_id=id;other_profile_id.profile_id="isolated-profile";
        refused_without_payload_change(archive,other_profile_id,capture.source_ids[1]);
        // With max_payload_bytes == 0 (unlimited), get_json() must still reject
        // mismatched metadata without allocating 256 MiB or mutating `out`, while
        // get_json_bounded() enforces an explicit caller-supplied read limit.
        raw_size(db,large.hash,256ull*1024*1024+1);
        error.clear();out={{"sentinel","unchanged"}};CHECK(!archive.get_json(id,"main",capture.source_ids[1],out,error));
        CHECK(!error.empty());CHECK(out==json({{"sentinel","unchanged"}}));
        error.clear();out={{"sentinel","unchanged"}};CHECK(!archive.get_json_bounded(id,"main",capture.source_ids[1],1024,out,error));
        CHECK(error.find("read limit")!=std::string::npos);CHECK(out==json({{"sentinel","unchanged"}}));
        raw_size(db,large.hash,large.raw);CHECK(archive.get_json(id,"main",capture.source_ids[1],out,error));CHECK(out==tool);
        auto other=id;other.conversation_id="another-chat";auto duplicate=archive.capture_messages(other,json::array({message,tool}));CHECK(duplicate.error.empty());CHECK(duplicate.source_ids.size()==2);CHECK(duplicate.source_ids[0]!=capture.source_ids[0]);CHECK(db.number("SELECT COUNT(*)FROM blobs")==2);
        const auto copied=record(db,duplicate.source_ids[1]);CHECK(copied.relative==large.relative);CHECK(copied.metadata==large.metadata);
        // Counterfactual diff: a changed transcript forks the branch, and the
        // tail after the fork point is reported entry by entry.
        const json changed={{"role","tool"},{"tool_call_id","fixture-call"},{"content","Changed counterfactual tool result."}};
        const auto fork=archive.capture_messages(id,json::array({message,changed}));
        CHECK(fork.error.empty());CHECK(fork.branch_id!=capture.branch_id);
        std::string diff_error;
        const auto diff=archive.diff_branch_tail(id,capture.branch_id,fork.branch_id,64,diff_error);
        CHECK(diff_error.empty());CHECK(diff.at("fork_seq").get<int64_t>()==1);
        const auto & entries=diff.at("entries");
        CHECK(entries.is_array()&&entries.size()==1);
        CHECK(entries[0].at("status")=="changed");
        CHECK(entries[0].at("parent").at("source_id")==capture.source_ids[1]);
        CHECK(entries[0].at("fork").at("source_id")==fork.source_ids[1]);
        CHECK(entries[0].at("parent").at("payload_sha256")!=entries[0].at("fork").at("payload_sha256"));
        // The entry cap truncates instead of growing without bound.
        const auto capped=archive.diff_branch_tail(id,capture.branch_id,fork.branch_id,0,diff_error);
        CHECK(diff_error.empty());CHECK(capped.at("entries").empty());CHECK(capped.at("truncated")==true);
        CHECK(archive.diff_branch_tail(id,"branch-other",fork.branch_id,64,diff_error).empty());
        CHECK(!diff_error.empty());
        // Trusted descriptor tampering, including narrowing-wrap version values.
        for(const char * field:{"root","format","alignment_bytes","logical_bytes"}) {
            auto bad=descriptor;
            if(std::string(field)=="root"){auto hash=bad.at("root").get<std::string>();hash[0]=hash[0]=='0'?'1':'0';bad["root"]=hash;}
            else if(std::string(field)=="format")bad[field]=uint64_t(4294967297ull);
            else if(std::string(field)=="alignment_bytes")bad[field]=uint64_t(4294971392ull);
            else bad[field]=descriptor.at(field).get<uint64_t>()+1;
            metadata(db,large.hash,bad.dump());refused_without_payload_change(archive,id,capture.source_ids[1]);metadata(db,large.hash,large.metadata);
        }
        metadata(db,large.hash,large.metadata,4294967297ll);refused_without_payload_change(archive,id,capture.source_ids[1]);metadata(db,large.hash,large.metadata);
        CHECK(archive.get_json(id,"main",capture.source_ids[1],out,error));CHECK(out.dump()==tool.dump());
        // Actual payload/frame corruption must fail before returning JSON.
        const auto file=profile/fs::u8path(large.relative);char original=0;
        {std::fstream f(file,std::ios::binary|std::ios::in|std::ios::out);CHECK(bool(f));f.read(&original,1);char changed=original^0x5a;f.seekp(0);f.write(&changed,1);}
        refused_without_payload_change(archive,id,capture.source_ids[1]);
        {std::fstream f(file,std::ios::binary|std::ios::in|std::ios::out);f.write(&original,1);CHECK(bool(f));}
        CHECK(archive.get_json(id,"main",capture.source_ids[1],out,error));CHECK(out.dump()==tool.dump());
        // Workspace admission failure cannot publish a journal row or damage
        // older evidence. This reserves tickets; it does not allocate192MiB.
        const auto events_before=db.number("SELECT COUNT(*)FROM events");
        {
            auto & workspace=llama_storage::shared_workspace();const auto stats=workspace.snapshot();auto full=workspace.try_acquire(stats.limit_bytes-stats.reserved_bytes);CHECK(bool(full));
            std::string source;error.clear();CHECK(!archive.append_event(id,"main","tool","message","success",json({{"content","Must not publish under workspace refusal"}}),source,error));CHECK(!error.empty());
        }
        CHECK(db.number("SELECT COUNT(*)FROM events")==events_before);CHECK(archive.get_json(id,"main",capture.source_ids[0],out,error));CHECK(out.dump()==message.dump());
        auto & workspace=llama_storage::shared_workspace();
        const auto before_read=workspace.snapshot();
        {
            auto busy=workspace.try_acquire(before_read.limit_bytes-before_read.reserved_bytes);
            CHECK(bool(busy));
            const json sentinel={{"sentinel","unchanged"}};
            out=sentinel;error.clear();
            auto lookup=[&] { return archive.get_json(id,"main",capture.source_ids[0],out,error); };
            CHECK(!lookup());
            CHECK(server_archive_read_admission::is_busy(error));
            CHECK(out==sentinel);
            unsigned attempts=0;
            CHECK(!server_archive_read_admission::read([&] { ++attempts; return lookup(); },
                [&] { return attempts==2; },error));
            CHECK(attempts==2);CHECK(error=="memory archive read cancelled");CHECK(out==sentinel);
        }
        {
            auto busy=workspace.try_acquire(before_read.limit_bytes-before_read.reserved_bytes);
            CHECK(bool(busy));
            auto release=std::async(std::launch::async,[ticket=std::move(busy)]() mutable {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                ticket.reset();
            });
            CHECK(server_archive_read_admission::read([&] {
                return archive.get_json(id,"main",capture.source_ids[0],out,error);
            },[] { return false; },error));
            release.get();
            CHECK(error.empty());CHECK(out==message);
        }
        CHECK(workspace.snapshot().reserved_bytes<=before_read.reserved_bytes);
        CHECK(db.number("SELECT COUNT(*)FROM events")==events_before);
        // Exercise the same anomaly-only sink seam used by the runtime, then
        // reopen the archive to prove the dump is durable and branch-scoped.
        server_flight_recorder::flight_recorder recorder;
        server_flight_recorder::record_fields event;
        event.scope_hash=std::string(64,'a');event.prefix_hash=std::string(64,'b');
        event.operation_id="req-"+std::string(64,'c');
        event.where=server_flight_recorder::stage::cache_admission;
        event.decision=server_flight_recorder::admission::refused;
        event.why=server_flight_recorder::reason::memory_pressure;
        event.payload_bytes=3ll*1024*1024*1024;
        event.workspace_required_bytes=4096;event.workspace_available_bytes=0;
        std::string dump_source;size_t sink_calls=0;
        auto sink=[&](uint64_t sequence,const json & snapshot){
            ++sink_calls;
            CHECK(archive.append_auxiliary_event(id,"main","runtime","flight_recorder_v1","anomaly",
                    "flight-test:"+std::to_string(sequence),snapshot,dump_source,error));
        };
        CHECK(server_flight_recorder::record_and_maybe_dump(recorder,event,false,sink)!=0);
        CHECK(sink_calls==0);
        CHECK(server_flight_recorder::record_and_maybe_dump(recorder,event,true,sink)!=0);
        CHECK(sink_calls==1 && !dump_source.empty());
        server_memory_archive::archive reopened(root,8*1024*1024,0);
        CHECK(reopened.get_json(id,"main",dump_source,out,error));
        CHECK(out.at("entries").size()==2);
        CHECK(out.at("entries").at(1).at("payload_bytes")==event.payload_bytes);
        CHECK(out.at("entries").at(1).at("workspace_required_bytes")==4096);
        auto foreign=id;foreign.conversation_id="unrelated-flight-chat";
        error.clear();CHECK(!reopened.get_json(foreign,"main",dump_source,out,error));
        sqlite3_close(db.value);db.value=nullptr;
        // Keep the existing 1MiB quota contract unchanged; orphan physical bytes
        // count even though they have no SQLite row. Maintained counter updates
        // atomically inside transactions and reconciles at open / maintenance.
        const auto quota_root=root/"quota";server_memory_archive::archive small_archive(quota_root,1024*1024,0);
        auto qid=id;qid.profile_id="quota-profile";auto first=small_archive.capture_messages(qid,json::array({message}));CHECK(first.error.empty());CHECK(first.source_ids.size()==1);
        const auto qprofile=quota_root/hash_sha256_hex(qid.profile_id.data(),qid.profile_id.size());
        {std::ofstream orphan(qprofile/"owned-orphan.dat",std::ios::binary);std::array<char,64*1024> chunk{};for(int i=0;i<15;++i)orphan.write(chunk.data(),chunk.size());CHECK(bool(orphan));}
        // Reconcile explicitly on the same instance: catches the orphan.
        uint64_t reconciled_bytes=0;error.clear();
        CHECK(small_archive.reconcile_quota_usage(qid,reconciled_bytes,error));
        CHECK(reconciled_bytes>=15ull*64*1024);
        std::string source;error.clear();CHECK(!small_archive.append_event(qid,"main","tool","message","success",json({{"content","Refuse quota expansion"}}),source,error));CHECK(error.find("quota")!=std::string::npos);
        // Fresh archive reopen must also reconcile automatically and refuse.
        server_memory_archive::archive small_reopened(quota_root,1024*1024,0);
        source.clear();error.clear();CHECK(!small_reopened.append_event(qid,"main","tool","message","success",json({{"content","Refuse quota expansion after reopen"}}),source,error));CHECK(error.find("quota")!=std::string::npos);
        CHECK(small_archive.get_json(qid,"main",first.source_ids[0],out,error));CHECK(out.dump()==message.dump());
        // Test batched auxiliary append: durable across reopen, idempotent, conflict-safe.
        {
            const auto batch_root=root/"batch";
            server_memory_archive::archive batch_archive(batch_root,8*1024*1024,0);
            auto bid=id;bid.profile_id="batch-profile";bid.conversation_id="batch-chat";
            std::vector<server_memory_archive::archive::auxiliary_event_batch_item> items;
            for(int i=0;i<10;++i){
                items.push_back({"memory","working_state_v2_chunk","derived","bkey-"+std::to_string(i),json({{"idx",i},{"text","batch-val-"+std::to_string(i)}}),{}});
            }
            error.clear();CHECK(batch_archive.append_auxiliary_events_batch(bid,"main",items,error));
            std::vector<std::string> first_ids;for(const auto & it:items){CHECK(!it.source_id.empty());first_ids.push_back(it.source_id);}
            // Retry is idempotent.
            error.clear();CHECK(batch_archive.append_auxiliary_events_batch(bid,"main",items,error));
            for(size_t i=0;i<items.size();++i)CHECK(items[i].source_id==first_ids[i]);
            // Key reuse with different payload is refused.
            std::vector<server_memory_archive::archive::auxiliary_event_batch_item> conflict={
                {"memory","working_state_v2_chunk","derived","bkey-0",json({{"idx",999},{"text","conflict"}}),{}}
            };
            error.clear();CHECK(!batch_archive.append_auxiliary_events_batch(bid,"main",conflict,error));
            // Reopen and verify all 10 records are durable.
            server_memory_archive::archive batch_reopened(batch_root,8*1024*1024,0);
            for(size_t i=0;i<first_ids.size();++i){
                json got;error.clear();CHECK(batch_reopened.get_json(bid,"main",first_ids[i],got,error));
                CHECK(got.at("idx")==int(i));
            }
        }
        // Inject a permission-denied filesystem error at the quota traversal
        // boundary during reconciliation / fresh open. Must fail before publishing
        // a row, and prior durable evidence must remain readable.
        {
        const auto accounting_root=root/"accounting-error";
        server_memory_archive::archive accounting_archive(accounting_root,8*1024*1024,0);
        auto aid=id;aid.profile_id="accounting-profile";aid.conversation_id="accounting-chat";
        auto accounted=accounting_archive.capture_messages(aid,json::array({message}));
        CHECK(accounted.error.empty() && accounted.source_ids.size()==1);
        const auto aprofile=accounting_root/hash_sha256_hex(aid.profile_id.data(),aid.profile_id.size());
        database accounting_db(aprofile/"archive.sqlite");
        const auto accounting_events_before=accounting_db.number("SELECT COUNT(*) FROM events");
        server_memory_archive::archive accounting_fresh(accounting_root,8*1024*1024,0);
        server_memory_archive::test_support::set_archive_quota_walk_failure(true);
        source.clear();error.clear();
        const bool appended=accounting_fresh.append_event(aid,"main","tool","message","success",
                json({{"content","Must refuse incomplete quota accounting"}}),source,error);
        server_memory_archive::test_support::set_archive_quota_walk_failure(false);
        CHECK(!appended);
        CHECK(error.find("quota accounting")!=std::string::npos);
        CHECK(source.empty());
        CHECK(accounting_db.number("SELECT COUNT(*) FROM events")==accounting_events_before);
        CHECK(accounting_archive.get_json(aid,"main",accounted.source_ids[0],out,error));
        CHECK(out.dump()==message.dump());
        }
        legacy_fixture(root/"legacy");
        CHECK(root.parent_path()==cwd);fs::remove_all(root);owned=false;
        std::printf("archive storage: %u CPU fixture checks passed\n",checks);return 0;
    }catch(const std::exception & e){std::fprintf(stderr,"%s\n",e.what());std::error_code ec;
        if(owned && root.parent_path()==cwd)fs::remove_all(root,ec);return 1;}
#endif
}
