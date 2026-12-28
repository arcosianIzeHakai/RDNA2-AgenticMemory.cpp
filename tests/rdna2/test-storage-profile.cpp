#include "llama-storage.h"
#define NOMINMAX
#include <windows.h>
#include <bcrypt.h>
#include <winioctl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <string>
namespace fs=std::filesystem;
static unsigned checks=0;
#define CHECK(x) do{++checks;if(!(x))throw std::runtime_error(std::to_string(__LINE__)+": " #x);}while(false)
static bool abort_now(void*){return true;}
static bool abort_pending(void*data){return ++*static_cast<unsigned*>(data)>=4;}
static std::vector<unsigned char> read(const fs::path&p){std::ifstream f(p,std::ios::binary);return {std::istreambuf_iterator<char>(f),{}};}
static void write(const fs::path&p,const std::vector<unsigned char>&v){std::ofstream f(p,std::ios::binary|std::ios::trunc);f.write((const char*)v.data(),std::streamsize(v.size()));CHECK(bool(f));}
static void repair_checksum(std::vector<unsigned char>&v){
    BCRYPT_ALG_HANDLE a=nullptr;BCRYPT_HASH_HANDLE h=nullptr;unsigned char hash[32];
    CHECK(BCryptOpenAlgorithmProvider(&a,BCRYPT_SHA256_ALGORITHM,nullptr,0)>=0);
    CHECK(BCryptCreateHash(a,&h,nullptr,0,nullptr,0,0)>=0);
    CHECK(BCryptHashData(h,v.data(),ULONG(v.size()-32),0)>=0);CHECK(BCryptFinishHash(h,hash,32,0)>=0);
    BCryptDestroyHash(h);BCryptCloseAlgorithmProvider(a,0);std::memcpy(v.data()+v.size()-32,hash,32);
}
static DWORD child(const fs::path&root,int expected){
    wchar_t exe[32768]={};CHECK(GetModuleFileNameW(nullptr,exe,32768)>0);
    std::wstring command=L"\""+std::wstring(exe)+L"\" --cached \""+root.wstring()+L"\" "+std::to_wstring(expected);
    STARTUPINFOW startup={};startup.cb=sizeof(startup);PROCESS_INFORMATION process={};
    CHECK(CreateProcessW(exe,command.data(),nullptr,nullptr,FALSE,CREATE_NO_WINDOW,nullptr,root.c_str(),&startup,&process));
    const DWORD waited=WaitForSingleObject(process.hProcess,30000);DWORD code=999;
    if(waited==WAIT_OBJECT_0)GetExitCodeProcess(process.hProcess,&code);else TerminateProcess(process.hProcess,999);
    CloseHandle(process.hThread);CloseHandle(process.hProcess);CHECK(waited==WAIT_OBJECT_0);return code;
}
struct reenter {std::string root;unsigned calls=0;};
static bool abort_reenter(void*data){auto&p=*static_cast<reenter*>(data);++p.calls;llama_storage_profile out={};const auto status=llama_storage_profile_get(p.root.c_str(),true,nullptr,nullptr,&out);CHECK(status==LLAMA_STORAGE_FALLBACK);return true;}
struct rename_probe {fs::path source,destination;bool attempted=false,moved=false;DWORD error=0;};
static bool abort_rename(void*data){auto&p=*static_cast<rename_probe*>(data);p.attempted=true;p.moved=MoveFileExW(p.source.c_str(),p.destination.c_str(),0)!=FALSE;p.error=GetLastError();if(p.moved)CHECK(MoveFileExW(p.destination.c_str(),p.source.c_str(),0));return true;}
static bool junction(const fs::path&link,const fs::path&target){
    if(!CreateDirectoryW(link.c_str(),nullptr))return false;
    HANDLE dir=CreateFileW(link.c_str(),GENERIC_WRITE,FILE_SHARE_READ|FILE_SHARE_WRITE,nullptr,OPEN_EXISTING,FILE_FLAG_BACKUP_SEMANTICS|FILE_FLAG_OPEN_REPARSE_POINT,nullptr);
    if(dir==INVALID_HANDLE_VALUE)return false;
    struct mount {DWORD tag;USHORT length,reserved,sub_offset,sub_length,print_offset,print_length;wchar_t text[1];};
    const auto sub=L"\\??\\"+target.wstring(),print=target.wstring();
    const size_t path_bytes=(sub.size()+1+print.size()+1)*sizeof(wchar_t);
    std::vector<unsigned char> bytes(offsetof(mount,text)+path_bytes);auto*r=reinterpret_cast<mount*>(bytes.data());
    r->tag=IO_REPARSE_TAG_MOUNT_POINT;r->length=USHORT(8+path_bytes);r->sub_length=USHORT(sub.size()*2);r->print_offset=USHORT((sub.size()+1)*2);r->print_length=USHORT(print.size()*2);
    std::memcpy(r->text,sub.c_str(),(sub.size()+1)*2);std::memcpy((unsigned char*)r->text+r->print_offset,print.c_str(),(print.size()+1)*2);
    DWORD done=0;const bool ok=DeviceIoControl(dir,FSCTL_SET_REPARSE_POINT,bytes.data(),DWORD(bytes.size()),nullptr,0,&done,nullptr)!=FALSE;CloseHandle(dir);return ok;
}
int main(int argc,char**argv){try{
    if(argc==4 && std::string(argv[1])=="--cached"){
        llama_storage_profile p={};const auto status=llama_storage_profile_get(argv[2],false,abort_now,nullptr,&p);
        return status==std::stoi(argv[3])?0:2;
    }
    CHECK(argc==2);const auto base=fs::absolute(fs::u8path(argv[1]));CHECK(base.root_name()==L"D:");CHECK(!fs::exists(base));
    const auto root=base/"cache-root";fs::create_directories(root/"model-a");fs::create_directories(root/"model-b");
    const auto path=root.u8string();llama_storage_profile p={};
    CHECK(llama_storage_profile_get(path.c_str(),true,nullptr,nullptr,&p)==LLAMA_STORAGE_READY);
    CHECK(p.schema==LLAMA_STORAGE_PROFILE_SCHEMA);CHECK(p.candidates_completed>0);CHECK(p.workspace_bytes<=32ull*1024*1024);
    CHECK(p.schema==5);CHECK(p.calibration_bytes>=64ull*1024*1024);CHECK(p.candidates_completed<=64);
    CHECK(p.alignment_bytes==std::max(p.logical_sector_bytes,p.physical_sector_bytes));
    CHECK(std::isfinite(p.read.bytes_per_second)&&p.read.bytes_per_second>0);CHECK(std::isfinite(p.write.bytes_per_second)&&p.write.bytes_per_second>0);
    CHECK(uint64_t(p.read.block_bytes)*p.read.queue_depth<=p.workspace_bytes);CHECK(uint64_t(p.write.block_bytes)*p.write.queue_depth<=p.workspace_bytes);
    fs::path profile;
    for(const auto&e:fs::directory_iterator(root))if(e.path().extension()==L".profile"){CHECK(profile.empty());profile=e.path();}
    CHECK(!profile.empty());const auto original=read(profile);CHECK(original.size()>760 && original.size()<4096);
    // Two model callers use the same root; a fresh process must hit the same
    // volume profile without performing another calibration, even with abort.
    llama_storage_profile cached={};CHECK(llama_storage_profile_get(path.c_str(),false,abort_now,nullptr,&cached)==LLAMA_STORAGE_CACHED);
    CHECK(std::strcmp(cached.volume_id,p.volume_id)==0);CHECK(child(root,LLAMA_STORAGE_CACHED)==0);
    // Storage-investigation Phase 4: repeated in-process lookups reuse the
    // cached volume facts skeleton; every facts-derived field must match the
    // originally calibrated profile exactly (free_bytes excluded: it is a
    // calibration-time snapshot in the persisted record).
    CHECK(std::strcmp(cached.filesystem,p.filesystem)==0);
    CHECK(std::strcmp(cached.host_id,p.host_id)==0);
    CHECK(cached.capacity_bytes==p.capacity_bytes && cached.host_memory_bytes==p.host_memory_bytes);
    CHECK(cached.logical_sector_bytes==p.logical_sector_bytes && cached.physical_sector_bytes==p.physical_sector_bytes && cached.alignment_bytes==p.alignment_bytes);
    CHECK(cached.drive_type==p.drive_type && cached.bus_type==p.bus_type && cached.device_number==p.device_number && cached.device_partition==p.device_partition);
    // Storage-closeout Phase 3: a DIFFERENT folder on the same volume reuses
    // the volume-keyed facts skeleton (CACHED, identical facts fields)
    // instead of re-deriving volume facts for the new folder.
    const auto other_path=(root/"model-a").u8string();llama_storage_profile other={};
    CHECK(llama_storage_profile_get(other_path.c_str(),false,abort_now,nullptr,&other)==LLAMA_STORAGE_CACHED);
    CHECK(std::strcmp(other.volume_id,p.volume_id)==0);
    CHECK(std::strcmp(other.filesystem,p.filesystem)==0 && std::strcmp(other.host_id,p.host_id)==0);
    CHECK(other.logical_sector_bytes==p.logical_sector_bytes && other.physical_sector_bytes==p.physical_sector_bytes && other.alignment_bytes==p.alignment_bytes);
    CHECK(other.drive_type==p.drive_type && other.bus_type==p.bus_type && other.capacity_bytes==p.capacity_bytes);
    reenter re{path};llama_storage_profile cancelled={};
    CHECK(llama_storage_profile_get(path.c_str(),true,abort_reenter,&re,&cancelled)==LLAMA_STORAGE_CANCELLED);CHECK(re.calls>0);CHECK(read(profile)==original);
    CHECK(llama_storage_profile_get(path.c_str(),false,abort_now,nullptr,&cached)==LLAMA_STORAGE_CACHED);
    unsigned abort_calls=0;
    CHECK(llama_storage_profile_get(path.c_str(),true,abort_pending,&abort_calls,&cancelled)==LLAMA_STORAGE_CANCELLED);
    CHECK(cancelled.cancelled_inflight_requests>0);CHECK(cancelled.drained_inflight_requests==cancelled.cancelled_inflight_requests);CHECK(read(profile)==original);
    const auto cancelled_count=cancelled.cancelled_inflight_requests,drained_count=cancelled.drained_inflight_requests;
    rename_probe rename{base,base.parent_path()/(base.filename().wstring()+L".renamed")};
    CHECK(llama_storage_profile_get(path.c_str(),true,abort_rename,&rename,&cancelled)==LLAMA_STORAGE_CANCELLED);
    CHECK(rename.attempted&&!rename.moved);CHECK(rename.error==ERROR_SHARING_VIOLATION||rename.error==ERROR_ACCESS_DENIED);
    // Only this newly owned fixture's profile is modified. Unknown/corrupt
    // persisted bytes must never be trusted in another process.
    for(int attack=0;attack<6;++attack){auto bad=original;
        if(attack==0)bad.resize(7);
        if(attack==1)bad.resize(5000,0);
        if(attack==2)bad[20]^=1;
        // Schema2/3/4/5 wire offset688 is read queue_depth;692 is read rate.
        if(attack==3){for(size_t i=688;i<692;++i)bad[i]=255;repair_checksum(bad);}
        if(attack==4){uint64_t nan=0x7ff8000000000001ull;for(unsigned i=0;i<8;++i)bad[692+i]=(unsigned char)(nan>>(8*i));repair_checksum(bad);}
        // A correctly checksummed/named previous-policy profile must not reuse
        // its selection after schema5's per-mode read finalist policy.
        if(attack==5){bad[8]=4;bad[9]=bad[10]=bad[11]=0;repair_checksum(bad);}
        write(profile,bad);
        if(attack>=3){
            static const char hex[]="0123456789abcdef";std::string hash;
            for(size_t i=bad.size()-32;i<bad.size();++i){hash+=hex[bad[i]>>4];hash+=hex[bad[i]&15];}
            const auto name=profile.filename().u8string();const auto dash=name.find_last_of('-');CHECK(dash!=std::string::npos);
            const auto forged=root/fs::u8path(name.substr(0,dash+1)+hash+".profile");
            CHECK(forged.parent_path()==root && forged!=profile && !fs::exists(forged));write(forged,bad);
        }
        CHECK(child(root,LLAMA_STORAGE_CANCELLED)==0);CHECK(read(profile)==bad);
    }
    write(profile,original);CHECK(child(root,LLAMA_STORAGE_CACHED)==0);
    // Drift is immediately observable but automatic recalibration respects its
    // cooldown. Explicit invalidation overrides it, without deleting a profile.
    const uint64_t observed=8ull*1024*1024;
    const double slow_ms=double(observed)*1000.0/p.read.bytes_per_second*4;
    for(int i=0;i<3;++i)CHECK(llama_storage_report_transfer(path.c_str(),LLAMA_STORAGE_READ,observed,slow_ms,true)==LLAMA_STORAGE_READY);
    CHECK(llama_storage_profile_get(path.c_str(),false,abort_now,nullptr,&cached)==LLAMA_STORAGE_CACHED);CHECK(cached.recalibration_pending==1);
    CHECK(cached.last_transfer_bytes==observed);CHECK(llama_storage_profile_invalidate(path.c_str())==LLAMA_STORAGE_READY);
    CHECK(child(root,LLAMA_STORAGE_CANCELLED)==0);
    CHECK(!fs::exists(profile)); // Valid obsolete generation pruned; unknown attack files remain.
    CHECK(llama_storage_profile_get(path.c_str(),false,abort_now,nullptr,&cached)==LLAMA_STORAGE_CANCELLED);
    // Reparse directories are refused before scratch/profile writes.
    const auto link=base/"junction-like-link";
    CHECK(junction(link,root));
    CHECK(llama_storage_profile_get(link.u8string().c_str(),false,abort_now,nullptr,&cached)==LLAMA_STORAGE_FALLBACK);
    CHECK(fs::exists(root));
    std::cout<<"PASS checks="<<checks<<" candidates="<<p.candidates_completed<<" workspace="<<p.workspace_bytes<<" cancelled_pending="<<cancelled_count<<" drained_pending="<<drained_count<<" read_mode="<<p.read.mode<<" read_block="<<p.read.block_bytes<<" read_qd="<<p.read.queue_depth<<" read_Bps="<<p.read.bytes_per_second<<" write_mode="<<p.write.mode<<" write_block="<<p.write.block_bytes<<" write_qd="<<p.write.queue_depth<<" write_Bps="<<p.write.bytes_per_second<<" final_flush_ms="<<p.write.final_flush_ms<<" fixture="<<base.u8string()<<" no_GPU=true\n";
    return 0;
}catch(const std::exception&e){std::cerr<<"FAIL "<<e.what()<<"\n";return 1;}}
