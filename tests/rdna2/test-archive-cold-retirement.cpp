#include "server-memory-archive.h"
#include "server-archive-blob-lease.h"
#include "hash/hash.h"
#include "sqlite3.h"
#include <fstream>
#include <cstdio>
#include <thread>
#include <windows.h>
namespace fs=std::filesystem;
using namespace server_memory_archive;
static unsigned checks=0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::string(#x)+" line "+std::to_string(__LINE__)); } while(0)
static identity id{"retirement-fixture","chat","main"};
static std::string payload(int variant=0) { std::string s; for(int i=0;i<20000;++i) s+="record-"+std::to_string(i%200)+": original value and caveat remain byte exact."+std::to_string(variant)+"\n"; return s; }
static fs::path profile(const fs::path &root) { return root/"archive"/hash_sha256_hex(id.profile_id.data(),id.profile_id.size()); }
static void touch(const fs::path&p) { std::ofstream(p,std::ios::binary)<<"ready"; }
static void wait_file(const fs::path&p) { for(int i=0;i<10000 && !fs::exists(p);++i) Sleep(2); CHECK(fs::exists(p)); }
static std::string scalar(const fs::path&p,const char*sql) { sqlite3 *db=nullptr;CHECK(sqlite3_open(p.u8string().c_str(),&db)==SQLITE_OK);sqlite3_stmt*row=nullptr;CHECK(sqlite3_prepare_v2(db,sql,-1,&row,nullptr)==SQLITE_OK);std::string s;if(sqlite3_step(row)==SQLITE_ROW){const auto*v=sqlite3_column_text(row,0);if(v)s=reinterpret_cast<const char*>(v);}sqlite3_finalize(row);sqlite3_close(db);return s; }
static void sql(const fs::path&p,const char*text) { sqlite3 *db=nullptr;CHECK(sqlite3_open(p.u8string().c_str(),&db)==SQLITE_OK);CHECK(sqlite3_exec(db,text,nullptr,nullptr,nullptr)==SQLITE_OK);sqlite3_close(db); }
static HANDLE spawn(const std::wstring&args) { wchar_t exe[32768];CHECK(GetModuleFileNameW(nullptr,exe,32768));std::wstring command=L"\""+std::wstring(exe)+L"\" "+args;STARTUPINFOW startup{};startup.cb=sizeof(startup);PROCESS_INFORMATION child{};CHECK(CreateProcessW(exe,command.data(),nullptr,nullptr,FALSE,CREATE_NO_WINDOW,nullptr,nullptr,&startup,&child));CloseHandle(child.hThread);return child.hProcess; }
static DWORD join(HANDLE h) { CHECK(WaitForSingleObject(h,30000)==WAIT_OBJECT_0);DWORD code=99;CHECK(GetExitCodeProcess(h,&code));CloseHandle(h);return code; }
int main(int argc,char**argv) {try {
 CHECK(argc>=3); std::string action=argv[1];fs::path root=fs::u8path(argv[2]);
 if(action=="--ctest") {root/="cold-retirement-"+std::to_string(GetCurrentProcessId())+"-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());action="--run";}
 archive store(root/"archive",128ull*1024*1024,0);std::string error;
 if(action=="--reader") {
  CHECK(argc==4);auto scan=store.open_source_scan(id,"main",error);CHECK(scan);source_metadata metadata;bool found=false;CHECK(scan->find(argv[3],metadata,found,error));CHECK(found);source_text_sink sink;std::string text;sink.stage=[&](std::string_view s,bool content){if(content)text.append(s);return true;};unsigned commits=0,aborts=0;sink.commit=[&](const source_metadata&,bool){++commits;return true;};sink.abort=[&]{++aborts;};unsigned polls=0;
  const bool visited=store.visit_source_text_staged(*scan,metadata,sink,[&]{if(++polls==2){touch(root/"reader-ready");wait_file(root/"reader-release");}return false;},error);CHECK(visited);CHECK(error.empty());CHECK(commits==1);CHECK(aborts==0);CHECK(text==payload()+"\n");json restored;CHECK(store.get_json(id,"main",argv[3],restored,error));CHECK(restored==json({{"role","user"},{"content",payload()}}));return 0;
 }
 if(action=="--crash") {
  CHECK(argc==4);archive::cold_retirement_result r;
  store.retire_cold_source(id,argv[3],r,error,[&]{if(scalar(profile(root)/"archive.sqlite","SELECT state FROM cold_generation_retirements WHERE state='retire_intent'")=="retire_intent") std::_Exit(77);return false;});return 9;
 }
 CHECK(action=="--run"); CHECK(!fs::exists(root));fs::create_directories(root);
 json message={{"role","user"},{"content",payload()}};auto cap=store.capture_messages(id,json::array({message}));CHECK(cap.error.empty());CHECK(cap.source_ids.size()==1);const auto source=cap.source_ids[0];
 CHECK(store.cooperative_blob_readers_declared(id,error));CHECK(error.empty());
 auto page=store.find_cold_maintenance(id.profile_id,INT64_MAX,1,error);CHECK(page.size()==1);CHECK(page[0].scope.conversation_id==id.conversation_id);CHECK(!page[0].pending_retirement);CHECK(page[0].source_id==source);
 auto missing=store.find_cold_maintenance("unrelated-profile",INT64_MAX,2,error);CHECK(missing.empty());CHECK(error.empty());
 const auto child=spawn(L"--reader \""+root.wstring()+L"\" "+fs::u8path(source).wstring());wait_file(root/"reader-ready");
 archive::cold_recompression_result compressed;CHECK(store.recompress_cold_source(id,source,compressed,error));CHECK(compressed.replaced);CHECK(compressed.verified);
 archive::cold_retirement_result retired;CHECK(!store.retire_cold_source(id,source,retired,error));CHECK(!error.empty());CHECK(retired.maintenance_state=="reader_busy");CHECK(fs::exists(profile(root)/compressed.original_path));
 touch(root/"reader-release");CHECK(join(child)==0);
 page=store.find_cold_maintenance(id.profile_id,0,1,error);CHECK(page.size()==1);CHECK(page[0].pending_retirement);CHECK(store.find_cold_retirements(id,2,error)==cap.source_ids);
 // An unqualified legacy profile retains its old generation.
 sql(profile(root)/"archive.sqlite","DELETE FROM archive_blob_reader_protocol");CHECK(!store.cooperative_blob_readers_declared(id,error));CHECK(error.empty());CHECK(store.retire_cold_source(id,source,retired,error));CHECK(!retired.retired);CHECK(retired.maintenance_state=="retained_legacy_readers_not_excluded");CHECK(fs::exists(profile(root)/compressed.original_path));
 CHECK(store.declare_cooperative_blob_readers(id,error));CHECK(store.cooperative_blob_readers_declared(id,error));
 unsigned polls=0;CHECK(!store.retire_cold_source(id,source,retired,error,[&]{return ++polls==3;}));CHECK(retired.maintenance_state=="cancelled");CHECK(fs::exists(profile(root)/compressed.original_path));
 const auto saved=root/"replacement-recovery-copy";fs::copy_file(profile(root)/compressed.replacement_path,saved);{std::ofstream damaged(profile(root)/compressed.replacement_path,std::ios::binary|std::ios::app);damaged<<'x';}CHECK(!store.retire_cold_source(id,source,retired,error));CHECK(retired.maintenance_state=="retained_error");CHECK(fs::exists(profile(root)/compressed.original_path));fs::copy_file(saved,profile(root)/compressed.replacement_path,fs::copy_options::overwrite_existing);

 // Intent survives abrupt process exit, preserving exact replacement and old file.
 CHECK(join(spawn(L"--crash \""+root.wstring()+L"\" "+fs::u8path(source).wstring()))==77);
 CHECK(scalar(profile(root)/"archive.sqlite","SELECT state FROM cold_generation_retirements")=="retire_intent");CHECK(fs::exists(profile(root)/compressed.original_path));
 archive reopened(root/"archive",128ull*1024*1024,0);json restored;CHECK(reopened.get_json(id,"main",source,restored,error));CHECK(restored==message);
 CHECK(reopened.retire_cold_source(id,source,retired,error));CHECK(retired.verified);CHECK(retired.retired);CHECK(retired.retired_bytes==compressed.original_bytes);CHECK(!fs::exists(profile(root)/compressed.original_path));CHECK(fs::file_size(profile(root)/compressed.replacement_path)==compressed.replacement_bytes);
 CHECK(scalar(profile(root)/"archive.sqlite","SELECT state FROM cold_generation_retirements")=="retired");CHECK(scalar(profile(root)/"archive.sqlite","SELECT state FROM cold_recompression_receipts")=="replacement_verified_original_retained_requires_reader_quiescence");
 CHECK(reopened.retire_cold_source(id,source,retired,error));CHECK(retired.retired_bytes==0);CHECK(reopened.find_cold_retirements(id,2,error).empty());CHECK(reopened.find_cold_maintenance(id.profile_id,INT64_MAX,2,error).empty());CHECK(reopened.get_json(id,"main",source,restored,error));CHECK(restored==message);

 // Recovery after intent plus missing old file credits zero bytes. The test
 // preserves the original outside the archive to model a crash after removal.
 json second_message={{"role","assistant"},{"content",payload(1)}};
 auto cap2=reopened.capture_messages(id,json::array({message,second_message}));CHECK(cap2.error.empty());CHECK(cap2.source_ids.size()==2);const auto source2=cap2.source_ids.back();
 archive::cold_recompression_result second_compressed;CHECK(reopened.recompress_cold_source(id,source2,second_compressed,error));CHECK(second_compressed.replaced);
 CHECK(join(spawn(L"--crash \""+root.wstring()+L"\" "+fs::u8path(source2).wstring()))==77);
 fs::rename(profile(root)/second_compressed.original_path,root/"simulated-removed-original");
 archive second_restart(root/"archive",128ull*1024*1024,0);CHECK(second_restart.retire_cold_source(id,source2,retired,error));CHECK(retired.recovered);CHECK(retired.retired);CHECK(retired.retired_bytes==0);CHECK(second_restart.get_json(id,"main",source2,restored,error));CHECK(restored==second_message);
 identity inactive=id;inactive.conversation_id="inactive-chat";json third_message={{"role","user"},{"content",payload(2)}};auto cap3=reopened.capture_messages(inactive,json::array({third_message}));CHECK(cap3.error.empty());page=reopened.find_cold_maintenance(id.profile_id,INT64_MAX,1,error);CHECK(page.size()==1);CHECK(page[0].scope.conversation_id=="inactive-chat");CHECK(page[0].source_id==cap3.source_ids[0]);CHECK(!page[0].pending_retirement);
 // Exclusive fence also refuses ordinary production readers.
 {archive_blob_lease exclusive(profile(root),archive_blob_lease::mode::exclusive);CHECK(!reopened.get_json(id,"main",source,restored,error));}
 CHECK(reopened.get_json(id,"main",source,restored,error));CHECK(restored==message);
 // A preexisting empty SQLite file is never automatically adopted.
 identity legacy{"legacy-profile","chat","main"};auto legacy_profile=root/"archive"/hash_sha256_hex(legacy.profile_id.data(),legacy.profile_id.size());fs::create_directories(legacy_profile);touch(legacy_profile/"archive.sqlite");
 // Replace fixture marker with an empty database, representing preexisting files.
 {std::ofstream out(legacy_profile/"archive.sqlite",std::ios::binary|std::ios::trunc);}
 auto legacy_cap=reopened.capture_messages(legacy,json::array({message}));CHECK(legacy_cap.error.empty());CHECK(!reopened.cooperative_blob_readers_declared(legacy,error));CHECK(error.empty());CHECK(reopened.declare_cooperative_blob_readers(legacy,error));
 // No original descriptor journal means legacy receipts stay intact.
 archive::cold_recompression_result legacy_compressed;CHECK(reopened.recompress_cold_source(legacy,legacy_cap.source_ids[0],legacy_compressed,error));CHECK(legacy_compressed.replaced);sql(legacy_profile/"archive.sqlite","DELETE FROM cold_generation_retirements");CHECK(reopened.retire_cold_source(legacy,legacy_cap.source_ids[0],retired,error));CHECK(retired.maintenance_state=="retained_legacy_descriptor_unavailable");CHECK(fs::exists(legacy_profile/legacy_compressed.original_path));
 std::printf("%u checks passed; old-snapshot process blocked retirement, exact content committed across verified lossless transcode, durable intent recovered and exact replacement survived restart\n",checks);return 0;
 }catch(const std::exception&ex){std::fprintf(stderr,"%s\n",ex.what());if(argc>=3){std::ofstream log(fs::u8path(argv[2])/"fixture-error.txt",std::ios::app);log<<argv[1]<<": "<<ex.what()<<"\n";}return 1;}}
