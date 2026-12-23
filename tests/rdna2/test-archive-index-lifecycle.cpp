#include "../../tools/server/server-memory-archive.h"
#include "hash/hash.h"
#include <sqlite3.h>
extern "C" {
#include "hash/sha256/sha256.h"
}

#include <array>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <stdexcept>

namespace fs = std::filesystem;
using namespace server_memory_archive;

static uint64_t checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); throw std::runtime_error("archive index lifecycle failure"); } } while (0)

struct hash_builder {
    sha256_t state{};
    hash_builder() { sha256_init(&state); }
    void bytes(const void * p, size_t n) { if (n) sha256_update(&state, static_cast<const unsigned char *>(p), n); }
    void integer(uint64_t v) { std::array<unsigned char,8> b{}; for (size_t i=0;i<b.size();++i) b[i]=static_cast<unsigned char>(v>>(8*i)); bytes(b.data(),b.size()); }
    void field(const std::string & s) { integer(s.size()); bytes(s.data(),s.size()); }
    std::string finish() { std::array<unsigned char,32> d{}; sha256_final(&state,d.data()); static constexpr char h[]="0123456789abcdef"; std::string r(64,'0'); for(size_t i=0;i<32;++i){r[2*i]=h[d[i]>>4];r[2*i+1]=h[d[i]&15];} return r; }
};

static std::string digest(const std::string & value) {
    hash_builder h; h.bytes(value.data(),value.size()); return h.finish();
}

static std::string catalog_digest(const std::vector<source_metadata> & rows) {
    hash_builder h; h.field("archive-source-catalog-v1");
    for (const auto & r : rows) { h.field(r.source_id); h.field(r.role); h.field(r.kind); h.field(r.status); h.field(r.payload_sha256); h.integer(r.raw_bytes); }
    h.integer(rows.size()); return h.finish();
}

static std::string generation_digest(const std::string & owner, const std::string & catalog,
                                    const std::string & snapshot, const std::string & payload) {
    hash_builder h; h.field("memory-archive-source-index-manifest-v1"); h.field(owner); h.field(catalog); h.field(snapshot); h.field(payload); return h.finish();
}

static std::string file_id(unsigned n) {
    static constexpr char h[]="0123456789abcdef"; std::string s(32,'0');
    for (size_t i=0;i<8;++i) { s[31-i]=h[n&15]; n>>=4; }
    return s;
}

static std::string publish_generation(archive & db, const identity & id, const std::string & owner,
                                      unsigned serial, std::string & generation) {
    std::string error; auto scan=db.open_source_scan(id,id.branch_id,error); CHECK(scan && error.empty());
    std::vector<source_metadata> rows; bool done=false;
    while(!done){ std::vector<source_metadata> page; CHECK(scan->next(64,page,done,error)); CHECK(error.empty()); rows.insert(rows.end(),page.begin(),page.end()); }
    const auto cat=catalog_digest(rows); const auto fid=file_id(serial);
    const json payload=json{{"format","test-lifecycle-v1"},{"file_id",fid},{"snapshot_identity",scan->snapshot_identity()},{"catalog_sha256",cat}};
    const auto bytes=payload.dump(); const auto gen=generation_digest(owner,cat,scan->snapshot_identity(),bytes);
    CHECK(db.begin_source_index_build(id,id.branch_id,owner,fid,error)); CHECK(error.empty());
    CHECK(db.record_source_index_file_ready(id,id.branch_id,owner,fid,gen,{"test-volume", "test-file-"+fid},4096,error)); CHECK(error.empty());
    CHECK(db.publish_source_index_manifest(*scan,owner,cat,bytes,generation,error)); CHECK(error.empty());
    return fid;
}

static std::vector<source_index_retirement_candidate> retirement_candidates(archive & db,
        const identity & id, std::string & error) {
    std::vector<source_index_retirement_candidate> all;
    std::string cursor; bool done=false;
    while(!done){
        std::vector<source_index_retirement_candidate> page;std::string next;
        CHECK(db.page_source_index_retirement_candidates(id,cursor,16,page,next,done,error));
        CHECK(error.empty()&&page.size()<=16);
        all.insert(all.end(),page.begin(),page.end());
        if(!next.empty())cursor=std::move(next);
    }
    return all;
}

int main() {
    try {
        const fs::path root=fs::path("D:/Codex/work/RDNA2-16GB-Runtime/.archive-index-lifecycle")/
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        archive db(root,64*1024*1024,0);
        identity id{"lifecycle-profile","lifecycle-chat","main",false};
        const auto captured=db.capture_messages(id,json::array({{{"role","user"},{"content","lifecycle seed"}}}));
        CHECK(captured.enabled && captured.error.empty()); id.branch_id=captured.branch_id;
        const auto owner=digest("lifecycle-owner"); std::string generation1,generation2,error;
        const auto file1=publish_generation(db,id,owner,1,generation1);
        std::string payload,loaded_generation,loaded_file;
        source_index_file_identity identity1;
        source_index_lease lease;
        CHECK(db.acquire_source_index_manifest(id,id.branch_id,owner,payload,loaded_generation,loaded_file,identity1,lease,error));
        CHECK(error.empty() && lease && loaded_generation==generation1 && loaded_file==file1);
        CHECK(identity1.volume_id=="test-volume" && identity1.file_id=="test-file-"+file1);
        std::string appended,append_error;
        CHECK(db.append_event(id,id.branch_id,"assistant","assistant_output","completed",
            json{{"role","assistant"},{"content","advance generation"}},appended,append_error));
        CHECK(append_error.empty() && !appended.empty());
        const auto file2=publish_generation(db,id,owner,2,generation2);
        CHECK(generation2!=generation1);
        std::vector<source_index_retirement_candidate> candidates;
        candidates=retirement_candidates(db,id,error);
        CHECK(error.empty() && candidates.empty()); // first generation remains leased
        lease.reset();
        const auto database=root/hash_sha256_hex(id.profile_id.data(),id.profile_id.size())/"archive.sqlite";
        sqlite3 * lease_db=nullptr;CHECK(sqlite3_open_v2(database.u8string().c_str(),&lease_db,SQLITE_OPEN_READWRITE|SQLITE_OPEN_FULLMUTEX,nullptr)==SQLITE_OK);
        sqlite3_stmt * unknown=nullptr;
        CHECK(sqlite3_prepare_v2(lease_db,"INSERT INTO source_index_leases(lease_id,file_id,conversation_id,branch_id,owner_key_sha256,generation_id,process_pid,process_instance,created_ms) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,0)",-1,&unknown,nullptr)==SQLITE_OK);
        sqlite3_bind_text(unknown,1,"ffffffffffffffffffffffffffffffff",32,SQLITE_STATIC);
        sqlite3_bind_text(unknown,2,file1.c_str(),int(file1.size()),SQLITE_TRANSIENT);
        sqlite3_bind_text(unknown,3,id.conversation_id.c_str(),int(id.conversation_id.size()),SQLITE_TRANSIENT);
        sqlite3_bind_text(unknown,4,id.branch_id.c_str(),int(id.branch_id.size()),SQLITE_TRANSIENT);
        sqlite3_bind_text(unknown,5,owner.c_str(),int(owner.size()),SQLITE_TRANSIENT);
        sqlite3_bind_text(unknown,6,generation1.c_str(),int(generation1.size()),SQLITE_TRANSIENT);
        sqlite3_bind_int64(unknown,7,INT64_C(4294967296));
        sqlite3_bind_text(unknown,8,"unknown-process-instance",-1,SQLITE_STATIC);
        CHECK(sqlite3_step(unknown)==SQLITE_DONE);sqlite3_finalize(unknown);sqlite3_close(lease_db);
        uint64_t reaped=0;
        CHECK(db.reap_stale_source_index_leases(id,reaped,error));CHECK(error.empty()&&reaped==0);
        candidates=retirement_candidates(db,id,error);
        CHECK(error.empty()&&std::none_of(candidates.begin(),candidates.end(),[&](const auto & c){return c.file_id==file1;}));
        CHECK(sqlite3_open_v2(database.u8string().c_str(),&lease_db,SQLITE_OPEN_READWRITE|SQLITE_OPEN_FULLMUTEX,nullptr)==SQLITE_OK);
        CHECK(sqlite3_exec(lease_db,"DELETE FROM source_index_leases WHERE lease_id='ffffffffffffffffffffffffffffffff'",nullptr,nullptr,nullptr)==SQLITE_OK);
        sqlite3_close(lease_db);
        candidates=retirement_candidates(db,id,error);
        CHECK(error.empty() && candidates.size()==1 && candidates[0].file_id==file1);
        source_index_lease lease2;
        CHECK(db.acquire_source_index_manifest(id,id.branch_id,owner,payload,loaded_generation,loaded_file,identity1,lease2,error));
        CHECK(error.empty()&&lease2&&loaded_generation==generation2&&loaded_file==file2);
        sqlite3 * raw=nullptr;CHECK(sqlite3_open_v2(database.u8string().c_str(),&raw,SQLITE_OPEN_READWRITE|SQLITE_OPEN_FULLMUTEX,nullptr)==SQLITE_OK);
        sqlite3_stmt * revoke=nullptr;
        CHECK(sqlite3_prepare_v2(raw,"DELETE FROM branch_archive_events WHERE conversation_id=?1 AND branch_id=?2 AND source_id=?3",-1,&revoke,nullptr)==SQLITE_OK);
        sqlite3_bind_text(revoke,1,id.conversation_id.c_str(),int(id.conversation_id.size()),SQLITE_TRANSIENT);
        sqlite3_bind_text(revoke,2,id.branch_id.c_str(),int(id.branch_id.size()),SQLITE_TRANSIENT);
        sqlite3_bind_text(revoke,3,captured.source_ids.front().c_str(),int(captured.source_ids.front().size()),SQLITE_TRANSIENT);
        CHECK(sqlite3_step(revoke)==SQLITE_DONE&&sqlite3_changes(raw)==1);sqlite3_finalize(revoke);sqlite3_close(raw);
        candidates=retirement_candidates(db,id,error);
        CHECK(error.empty()&&std::none_of(candidates.begin(),candidates.end(),[&](const auto & c){return c.file_id==file2;}));
        lease2.reset();
        candidates=retirement_candidates(db,id,error);
        const auto revoked=std::find_if(candidates.begin(),candidates.end(),[&](const auto & c){return c.file_id==file2;});
        CHECK(error.empty()&&revoked!=candidates.end()); // stale manifest row is not an active pointer after revision change
        std::string revoked_claim;
        CHECK(db.claim_source_index_retirement(id,*revoked,revoked_claim,error));
        CHECK(db.finish_source_index_retirement(id,*revoked,revoked_claim,false,error));
        auto wrong=candidates[0]; wrong.filesystem_id.file_id="foreign-file";
        std::string claim;
        CHECK(!db.claim_source_index_retirement(id,wrong,claim,error)); CHECK(claim.empty());
        CHECK(db.claim_source_index_retirement(id,candidates[0],claim,error)); CHECK(!claim.empty() && error.empty());
        std::string duplicate_claim;
        CHECK(!db.claim_source_index_retirement(id,candidates[0],duplicate_claim,error));
        CHECK(!duplicate_claim.size() && !error.empty()); // live claimant is never stolen
        CHECK(db.finish_source_index_retirement(id,candidates[0],claim,false,error)); CHECK(error.empty());
        candidates=retirement_candidates(db,id,error);
        CHECK(error.empty() && candidates.size()==2 &&
            std::any_of(candidates.begin(),candidates.end(),[&](const auto & c){return c.file_id==file1;}) &&
            std::any_of(candidates.begin(),candidates.end(),[&](const auto & c){return c.file_id==file2;}));
        std::fprintf(stderr,"archive index lifecycle checks=%llu\n",static_cast<unsigned long long>(checks));
        return 0;
    } catch(const std::exception & e) { std::fprintf(stderr,"archive index lifecycle failed after %llu checks: %s\n",static_cast<unsigned long long>(checks),e.what()); return 1; }
}
