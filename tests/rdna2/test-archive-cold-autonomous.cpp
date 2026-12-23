#include "server-memory-archive.h"
#include "server-archive-blob-lease.h"
#include "hash/hash.h"
#include "sqlite3.h"
#include <fstream>
#include <cstdio>
#include <chrono>
#include <windows.h>
namespace fs=std::filesystem;
using namespace server_memory_archive;
static unsigned checks=0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::string(#x)+" line "+std::to_string(__LINE__)); } while(0)
static fs::path profile(const fs::path & root,const identity & id) {return root/"archive"/hash_sha256_hex(id.profile_id.data(),id.profile_id.size());}
static void sql(const fs::path&p,const char*text) {sqlite3*db=nullptr;CHECK(sqlite3_open(p.u8string().c_str(),&db)==SQLITE_OK);CHECK(sqlite3_exec(db,text,nullptr,nullptr,nullptr)==SQLITE_OK);sqlite3_close(db);}
static std::string scalar(const fs::path&p,const char*text) {sqlite3*db=nullptr;CHECK(sqlite3_open(p.u8string().c_str(),&db)==SQLITE_OK);sqlite3_stmt*q=nullptr;CHECK(sqlite3_prepare_v2(db,text,-1,&q,nullptr)==SQLITE_OK);std::string s;if(sqlite3_step(q)==SQLITE_ROW){const auto*v=sqlite3_column_text(q,0);if(v)s=reinterpret_cast<const char*>(v);}sqlite3_finalize(q);sqlite3_close(db);return s;}
static void touch(const fs::path&p){std::ofstream(p)<<"ready";}
static void wait(const fs::path&p){for(int i=0;i<10000&&!fs::exists(p);++i)Sleep(2);CHECK(fs::exists(p));}
static HANDLE spawn(const std::wstring&args){wchar_t exe[32768];CHECK(GetModuleFileNameW(nullptr,exe,32768));std::wstring command=L"\""+std::wstring(exe)+L"\" "+args;STARTUPINFOW s{};s.cb=sizeof(s);PROCESS_INFORMATION c{};CHECK(CreateProcessW(exe,command.data(),nullptr,nullptr,FALSE,CREATE_NO_WINDOW,nullptr,nullptr,&s,&c));CloseHandle(c.hThread);return c.hProcess;}
static void join(HANDLE h){CHECK(WaitForSingleObject(h,30000)==WAIT_OBJECT_0);DWORD code=99;CHECK(GetExitCodeProcess(h,&code));CloseHandle(h);CHECK(code==0);}
static json message(int n){std::string text;for(int i=0;i<20000;++i)text+="record-"+std::to_string(i%200)+": original value and caveat remain byte exact."+std::to_string(n)+"\n";return {{"role","user"},{"content",text}};}
int main(int argc,char**argv){try{
 CHECK(argc==3);std::string action=argv[1];auto root=fs::u8path(argv[2]);if(action=="--ctest"){root/="autonomous-"+std::to_string(GetCurrentProcessId())+"-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());action="--run";}archive store(root/"archive",128ull*1024*1024,0);std::string error;
 if(action=="--lease"){archive_blob_lease lease(root/"archive",archive_blob_lease::mode::exclusive);touch(root/"lease-ready");wait(root/"lease-release");return 0;}
 if(action=="--sweep"){
  archive::cold_autonomous_cursor cursor;archive::cold_autonomous_result r;json receipts=json::array();
  unsigned calls=0;do{if(!store.run_cold_maintenance_step(100,cursor,r,error))throw std::runtime_error(error);CHECK(error.empty());if(r.worked)receipts.push_back({{"profile_hash",r.profile_hash},{"source_id",r.source_id},{"retired",r.retired},{"retired_bytes",r.retired_bytes},{"original_bytes",r.original_bytes},{"replacement_bytes",r.replacement_bytes},{"state",r.maintenance_state}});CHECK(++calls<100);}while(r.more);
  CHECK(receipts.size()==3);CHECK(receipts[0]["state"]=="retired");CHECK(receipts[0]["retired"]==true);std::ofstream(root/"receipts.json")<<receipts.dump(2);return 0;
 }
 CHECK(action=="--run");CHECK(!fs::exists(root));fs::create_directories(root);
 // Empty canonical-looking children force more than one bounded profile page.
 for(unsigned i=1;i<22;++i){char name[65];std::snprintf(name,sizeof(name),"%064x",i);fs::create_directories(root/"archive"/name);}
 identity a{"forgotten-a","chat-a","main"},b{"forgotten-b","chat-b","branch"},legacy{"never-adopted","legacy-chat","main"};
 auto ca=store.capture_messages(a,json::array({message(1)}));auto cb=store.capture_messages(b,json::array({message(2)}));CHECK(ca.error.empty());CHECK(cb.error.empty());a.branch_id=ca.branch_id;b.branch_id=cb.branch_id;
 identity young=a;young.conversation_id="young";auto cy=store.capture_messages(young,json::array({message(3)}));CHECK(cy.error.empty());
 identity pending=b;pending.conversation_id="pending";auto cp=store.capture_messages(pending,json::array({message(4)}));CHECK(cp.error.empty());pending.branch_id=cp.branch_id;
 sql(profile(root,a)/"archive.sqlite",("UPDATE events SET created_ms=10 WHERE source_id='"+ca.source_ids[0]+"'").c_str());
 sql(profile(root,b)/"archive.sqlite",("UPDATE events SET created_ms=10 WHERE source_id='"+cb.source_ids[0]+"'").c_str());
 archive::cold_recompression_result compressed;if(!store.recompress_cold_source(pending,cp.source_ids[0],compressed,error))throw std::runtime_error(error);CHECK(compressed.replaced);
 // A durable intent with a young timestamp must still take priority after restart.
 {std::ifstream in(profile(root,b)/compressed.original_path,std::ios::binary);std::string bytes((std::istreambuf_iterator<char>(in)),{});const auto sha=hash_sha256_hex(bytes.data(),bytes.size());sql(profile(root,b)/"archive.sqlite",("UPDATE cold_generation_retirements SET state='retire_intent',verified_file_sha256='"+sha+"'").c_str());}
 fs::create_directories(profile(root,legacy));{std::ofstream blank(profile(root,legacy)/"archive.sqlite");}
 auto cl=store.capture_messages(legacy,json::array({message(5)}));CHECK(cl.error.empty());sql(profile(root,legacy)/"archive.sqlite","UPDATE events SET created_ms=10");
 archive::cold_autonomous_result r;CHECK(store.run_profile_cold_maintenance_step(legacy,100,r,error));CHECK(r.maintenance_state=="cooperative_reader_epoch_unavailable");
 // A hash-looking junction must not grant root access to a foreign archive.
 identity outside{"outside","foreign-chat","main"};archive foreign(root/"foreign",128ull*1024*1024,0);auto cf=foreign.capture_messages(outside,json::array({message(6)}));CHECK(cf.error.empty());auto outside_profile=root/"foreign"/hash_sha256_hex(outside.profile_id.data(),outside.profile_id.size());sql(outside_profile/"archive.sqlite","UPDATE events SET created_ms=10");
 const auto junction=root/"archive"/std::string(64,'0');const auto cmd=L"cmd.exe /d /c mklink /J \""+junction.wstring()+L"\" \""+fs::absolute(outside_profile).wstring()+L"\" >nul";STARTUPINFOW si{};si.cb=sizeof(si);PROCESS_INFORMATION pi{};std::wstring command=cmd;CHECK(CreateProcessW(nullptr,command.data(),nullptr,nullptr,FALSE,CREATE_NO_WINDOW,nullptr,nullptr,&si,&pi));CloseHandle(pi.hThread);join(pi.hProcess);CHECK((GetFileAttributesW(junction.c_str())&FILE_ATTRIBUTE_REPARSE_POINT)!=0);
 auto lease=spawn(L"--lease \""+root.wstring()+L"\"");wait(root/"lease-ready");archive::cold_autonomous_cursor cursor;
 CHECK(store.run_cold_maintenance_step(100,cursor,r,error));CHECK(r.lease_busy);CHECK(!r.worked);CHECK(store.run_profile_cold_maintenance_step(a,100,r,error));CHECK(r.lease_busy);touch(root/"lease-release");join(lease);
 CHECK(store.run_cold_maintenance_step(100,cursor,r,error,[]{return true;}));CHECK(r.cancelled);CHECK(!r.worked);CHECK(cursor.profile_hash.empty());
 unsigned cancel_polls=0;CHECK(store.run_cold_maintenance_step(100,cursor,r,error,[&]{return ++cancel_polls==5;}));CHECK(r.cancelled);CHECK(!r.worked);CHECK(cancel_polls==5);
 // The child receives only root storage: no original profile IDs or live chat wakeup.
 join(spawn(L"--sweep \""+root.wstring()+L"\""));
 archive reopened(root/"archive",128ull*1024*1024,0);json restored;CHECK(reopened.get_json(a,a.branch_id,ca.source_ids[0],restored,error));CHECK(restored==message(1));CHECK(reopened.get_json(b,b.branch_id,cb.source_ids[0],restored,error));CHECK(restored==message(2));CHECK(reopened.get_json(pending,pending.branch_id,cp.source_ids[0],restored,error));CHECK(restored==message(4));CHECK(!fs::exists(profile(root,b)/compressed.original_path));
 CHECK(scalar(profile(root,legacy)/"archive.sqlite","SELECT count(*) FROM sqlite_master WHERE name='cold_recompression_receipts'")=="0");CHECK(scalar(outside_profile/"archive.sqlite","SELECT count(*) FROM sqlite_master WHERE name='cold_recompression_receipts'")=="0");
 CHECK(reopened.run_profile_cold_maintenance_step(young,100,r,error));CHECK(!r.worked);CHECK(r.maintenance_state=="nothing_eligible");
 // Future cutoff ages the untouched young blob without requiring a conversation.
 cursor={};unsigned units=0;do{CHECK(reopened.run_cold_maintenance_step(INT64_MAX,cursor,r,error));if(r.worked)++units;}while(r.more);CHECK(units==1);CHECK(reopened.get_json(young,young.branch_id,cy.source_ids[0],restored,error));CHECK(restored==message(3));
 // A failed member must advance the root keyset, allowing a valid peer.
 identity bad=a;bad.conversation_id="damaged-source";auto badcap=reopened.capture_messages(bad,json::array({message(7)}));CHECK(badcap.error.empty());bad.branch_id=badcap.branch_id;
 identity good=a;good.conversation_id="valid-peer";auto goodcap=reopened.capture_messages(good,json::array({message(8)}));CHECK(goodcap.error.empty());good.branch_id=goodcap.branch_id;
 const auto relative=scalar(profile(root,bad)/"archive.sqlite",("SELECT b.relative_path FROM blobs b JOIN events e ON e.blob_sha256=b.sha256 WHERE e.source_id='"+badcap.source_ids[0]+"'").c_str());
 const auto damaged=profile(root,bad)/fs::u8path(relative);const auto recovery=root/"bad-original-recovery";fs::copy_file(damaged,recovery);{std::ofstream out(damaged,std::ios::binary|std::ios::app);out<<'x';}
 cursor={};unsigned errors=0,progress=0,pages=0;do{const bool ok=reopened.run_cold_maintenance_step(INT64_MAX,cursor,r,error);if(!ok){++errors;CHECK(!error.empty());CHECK(r.more);}else if(r.worked){++progress;CHECK(r.source_id==goodcap.source_ids[0]);CHECK(r.retired);}CHECK(++pages<100);}while(r.more);CHECK(errors==1);CHECK(progress==1);CHECK(fs::exists(damaged));fs::copy_file(recovery,damaged,fs::copy_options::overwrite_existing);CHECK(reopened.get_json(bad,bad.branch_id,badcap.source_ids[0],restored,error));CHECK(restored==message(7));
 std::printf("%u checks passed: root-only restart, pending priority, age, cancellation, cross-process root lease, legacy and junction refusal, exact reopened content\n",checks);return 0;
 }catch(const std::exception&ex){std::fprintf(stderr,"%s\n",ex.what());if(argc==3)std::ofstream(fs::u8path(argv[2])/"fixture-error.txt",std::ios::app)<<argv[1]<<": "<<ex.what()<<"\n";return 1;}}
