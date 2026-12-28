// Independent finite Win32 IOCP baseline. No storage engine, Merkle or native payload calls.
// Default validates/prepares only; --execute is required for any payload I/O.
#include "llama-storage-workspace.h"
#include "nlohmann/json.hpp"
#define NOMINMAX
#include <windows.h>
#include <winioctl.h>
#include <psapi.h>
#include <bcrypt.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
namespace fs=std::filesystem;
using json=nlohmann::json;
using clock_type=std::chrono::steady_clock;
constexpr uint64_t MiB=1024ull*1024, reserve_bytes=2ull*1024*MiB, commit_reserve=192*MiB;
static double seconds(clock_type::time_point t){return std::chrono::duration<double>(clock_type::now()-t).count();}
static void require(bool ok,const char*why){if(!ok)throw std::runtime_error(std::string(why)+" win32="+std::to_string(GetLastError()));}
struct handle{
    HANDLE h=INVALID_HANDLE_VALUE;
    explicit handle(HANDLE v=INVALID_HANDLE_VALUE):h(v){}
    ~handle(){close();}
    handle(const handle&)=delete;handle&operator=(const handle&)=delete;
    void close(){if(h!=INVALID_HANDLE_VALUE && h){CloseHandle(h);h=INVALID_HANDLE_VALUE;}}
};
static std::string utf8(const std::wstring&w){if(w.empty())return{};int n=WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,w.data(),int(w.size()),nullptr,0,nullptr,nullptr);require(n>0,"UTF8 conversion");std::string out(n,'\0');require(WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,w.data(),int(w.size()),out.data(),n,nullptr,nullptr)==n,"UTF8 conversion");return out;}
static std::wstring final_name(HANDLE h){std::array<wchar_t,32768>buf{};DWORD n=GetFinalPathNameByHandleW(h,buf.data(),DWORD(buf.size()),FILE_NAME_NORMALIZED|VOLUME_NAME_GUID);require(n && n<buf.size(),"final path query");return{buf.data(),n};}
static bool prefix_equal(const std::wstring&a,const std::wstring&b){return a.size()>=b.size() && CompareStringOrdinal(a.data(),int(b.size()),b.data(),int(b.size()),TRUE)==CSTR_EQUAL;}
static std::string hash_bytes(const void*ptr,size_t size){
    BCRYPT_ALG_HANDLE alg=nullptr;BCRYPT_HASH_HANDLE hash=nullptr;std::array<unsigned char,32>d{};
    require(BCryptOpenAlgorithmProvider(&alg,BCRYPT_SHA256_ALGORITHM,nullptr,0)>=0,"metadata SHA provider");
    struct release{BCRYPT_ALG_HANDLE&a;BCRYPT_HASH_HANDLE&h;~release(){if(h)BCryptDestroyHash(h);if(a)BCryptCloseAlgorithmProvider(a,0);}}release_hash{alg,hash};
    require(BCryptCreateHash(alg,&hash,nullptr,0,nullptr,0,0)>=0,"metadata SHA create");
    require(size<=ULONG_MAX && BCryptHashData(hash,(PUCHAR)ptr,ULONG(size),0)>=0 && BCryptFinishHash(hash,d.data(),ULONG(d.size()),0)>=0,"metadata SHA finish");
    std::string out;const char*x="0123456789abcdef";for(auto b:d){out+=x[b>>4];out+=x[b&15];}return out;
}
static std::vector<unsigned char> small_file(const fs::path&p,size_t maximum){
    require(p.is_absolute() && p.root_name()==L"D:","D source file required");
    handle f(CreateFileW(p.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_FLAG_OPEN_REPARSE_POINT,nullptr));
    require(f.h!=INVALID_HANDLE_VALUE,"source file open");FILE_ATTRIBUTE_TAG_INFO a{};LARGE_INTEGER n{};
    require(GetFileInformationByHandleEx(f.h,FileAttributeTagInfo,&a,sizeof(a)) && !(a.FileAttributes&(FILE_ATTRIBUTE_DIRECTORY|FILE_ATTRIBUTE_REPARSE_POINT)) && GetFileSizeEx(f.h,&n) && n.QuadPart>0 && uint64_t(n.QuadPart)<=maximum,"bounded regular source file");
    std::vector<unsigned char>b(size_t(n.QuadPart));DWORD got=0;require(ReadFile(f.h,b.data(),DWORD(b.size()),&got,nullptr) && got==b.size(),"bounded source read");return b;
}
static std::string hash_metadata_file(const fs::path&p,uint64_t maximum){
    require(p.is_absolute() && p.root_name()==L"D:","D provenance file required");
    handle file(CreateFileW(p.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_FLAG_OPEN_REPARSE_POINT,nullptr));FILE_ATTRIBUTE_TAG_INFO a{};LARGE_INTEGER length{};
    require(file.h!=INVALID_HANDLE_VALUE && GetFileInformationByHandleEx(file.h,FileAttributeTagInfo,&a,sizeof(a)) && !(a.FileAttributes&(FILE_ATTRIBUTE_DIRECTORY|FILE_ATTRIBUTE_REPARSE_POINT)) && GetFileSizeEx(file.h,&length) && length.QuadPart>0 && uint64_t(length.QuadPart)<=maximum,"bounded regular provenance file");
    BCRYPT_ALG_HANDLE alg=nullptr;BCRYPT_HASH_HANDLE hash=nullptr;std::array<unsigned char,32>digest{};
    require(BCryptOpenAlgorithmProvider(&alg,BCRYPT_SHA256_ALGORITHM,nullptr,0)>=0,"provenance SHA provider");
    struct release{BCRYPT_ALG_HANDLE&a;BCRYPT_HASH_HANDLE&h;~release(){if(h)BCryptDestroyHash(h);if(a)BCryptCloseAlgorithmProvider(a,0);}}cleanup{alg,hash};
    require(BCryptCreateHash(alg,&hash,nullptr,0,nullptr,0,0)>=0,"provenance SHA create");std::array<unsigned char,65536>buffer{};uint64_t total=0;
    for(;;){DWORD n=0;require(ReadFile(file.h,buffer.data(),DWORD(buffer.size()),&n,nullptr),"provenance read");if(!n)break;require(total+n<=uint64_t(length.QuadPart) && BCryptHashData(hash,buffer.data(),n,0)>=0,"provenance SHA update");total+=n;}
    require(total==uint64_t(length.QuadPart) && BCryptFinishHash(hash,digest.data(),DWORD(digest.size()),0)>=0,"provenance SHA finish");std::string out;const char*x="0123456789abcdef";for(auto b:digest){out+=x[b>>4];out+=x[b&15];}return out;
}
struct directory{
    fs::path lexical;std::wstring canonical;std::vector<std::unique_ptr<handle>>pins;
    explicit directory(fs::path p):lexical(fs::absolute(p).lexically_normal()){
        require(lexical.root_name()==L"D:" && lexical.wstring().size()<=2048,"bounded local D directory required");
        const auto s=lexical.wstring();size_t end=3;
        for(;;){auto h=std::make_unique<handle>(CreateFileW(s.substr(0,end).c_str(),FILE_READ_ATTRIBUTES,FILE_SHARE_READ|FILE_SHARE_WRITE,nullptr,OPEN_EXISTING,FILE_FLAG_BACKUP_SEMANTICS|FILE_FLAG_OPEN_REPARSE_POINT,nullptr));FILE_ATTRIBUTE_TAG_INFO a{};
            require(h->h!=INVALID_HANDLE_VALUE && GetFileInformationByHandleEx(h->h,FileAttributeTagInfo,&a,sizeof(a)) && (a.FileAttributes&FILE_ATTRIBUTE_DIRECTORY) && !(a.FileAttributes&FILE_ATTRIBUTE_REPARSE_POINT),"non-reparse ancestor pin");pins.push_back(std::move(h));if(end==s.size())break;const auto next=s.find(L'\\',end==3?end:end+1);end=next==std::wstring::npos?s.size():next;}
        canonical=final_name(pins.back()->h);if(canonical.back()!=L'\\')canonical+=L'\\';
    }
    DWORD regular_owned(HANDLE file,bool allow_own_sparse_write=false)const{
        FILE_ATTRIBUTE_TAG_INFO a{};BY_HANDLE_FILE_INFORMATION id{};const auto final=final_name(file);
        const DWORD forbidden=FILE_ATTRIBUTE_DIRECTORY|FILE_ATTRIBUTE_REPARSE_POINT|FILE_ATTRIBUTE_COMPRESSED|(allow_own_sparse_write?0:FILE_ATTRIBUTE_SPARSE_FILE);
        require(GetFileInformationByHandleEx(file,FileAttributeTagInfo,&a,sizeof(a)) && !(a.FileAttributes&forbidden) && GetFileInformationByHandle(file,&id) && id.nNumberOfLinks==1 && prefix_equal(final,canonical) && final.find(L'\\',canonical.size())==std::wstring::npos,"owned regular uncompressed single-link payload required; sparse only in explicit fresh-write arm");
        return a.FileAttributes;
    }
};
static void atomic_json(const directory&root,const std::wstring&name,const json&value){
    require(name.find_first_of(L"\\/:")==std::wstring::npos,"receipt filename component");const auto target=root.canonical+name,temp=target+L".tmp";const auto text=value.dump(2)+"\n";
    require(text.size()<=8*MiB,"bounded output receipt");handle f(CreateFileW(temp.c_str(),GENERIC_WRITE,0,nullptr,CREATE_NEW,FILE_ATTRIBUTE_NORMAL|FILE_FLAG_OPEN_REPARSE_POINT,nullptr));require(f.h!=INVALID_HANDLE_VALUE,"receipt CREATE_NEW");root.regular_owned(f.h);DWORD written=0;
    require(WriteFile(f.h,text.data(),DWORD(text.size()),&written,nullptr) && written==text.size() && FlushFileBuffers(f.h),"receipt durable write");f.close();
    // Only this fresh fixture's own aggregate can be replaced; never adopt a foreign path.
    const DWORD attributes=GetFileAttributesW(target.c_str());if(attributes!=INVALID_FILE_ATTRIBUTES){handle old(CreateFileW(target.c_str(),FILE_READ_ATTRIBUTES,0,nullptr,OPEN_EXISTING,FILE_FLAG_OPEN_REPARSE_POINT,nullptr));require(old.h!=INVALID_HANDLE_VALUE,"existing own receipt open");root.regular_owned(old.h);}
    require(MoveFileExW(temp.c_str(),target.c_str(),MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH),"atomic receipt publication");
}
struct volume_facts{
    uint32_t logical=0,physical=0,alignment=0,serial=0,bus=0;uint64_t free=0;std::string id,filesystem;
    explicit volume_facts(const directory&dir){std::array<wchar_t,32768>root{};std::array<wchar_t,256>volume{};std::array<wchar_t,64>fsname{};DWORD s=0;ULARGE_INTEGER available{},total{},allfree{};
        require(GetVolumePathNameW(dir.canonical.c_str(),root.data(),DWORD(root.size())) && GetVolumeNameForVolumeMountPointW(root.data(),volume.data(),DWORD(volume.size())) && GetVolumeInformationW(root.data(),nullptr,0,&s,nullptr,nullptr,fsname.data(),DWORD(fsname.size())) && GetDiskFreeSpaceExW(root.data(),&available,&total,&allfree),"actual volume identity/facts");
        serial=s;free=available.QuadPart;id=utf8(volume.data())+":"+std::to_string(serial);filesystem=utf8(fsname.data());std::wstring device=volume.data();if(device.back()==L'\\')device.pop_back();handle h(CreateFileW(device.c_str(),0,FILE_SHARE_READ|FILE_SHARE_WRITE|FILE_SHARE_DELETE,nullptr,OPEN_EXISTING,0,nullptr));require(h.h!=INVALID_HANDLE_VALUE,"actual volume device open");
        STORAGE_PROPERTY_QUERY query{};query.PropertyId=StorageAccessAlignmentProperty;query.QueryType=PropertyStandardQuery;STORAGE_ACCESS_ALIGNMENT_DESCRIPTOR a{};DWORD got=0;
        require(DeviceIoControl(h.h,IOCTL_STORAGE_QUERY_PROPERTY,&query,sizeof(query),&a,sizeof(a),&got,nullptr) && got>=sizeof(a),"actual hardware sector alignment");logical=a.BytesPerLogicalSector;physical=a.BytesPerPhysicalSector;alignment=std::max(logical,physical);require(logical && physical && alignment<=65536 && !(alignment&(alignment-1)),"supported actual sector geometry");
        query.PropertyId=StorageDeviceProperty;std::array<unsigned char,4096>description{};if(DeviceIoControl(h.h,IOCTL_STORAGE_QUERY_PROPERTY,&query,sizeof(query),description.data(),DWORD(description.size()),&got,nullptr) && got>=sizeof(STORAGE_DEVICE_DESCRIPTOR))bus=((STORAGE_DEVICE_DESCRIPTOR*)description.data())->BusType;
    }
};
struct guard{
    std::atomic<bool>stop{false},abort{false};std::thread worker;std::mutex mutex;uint64_t samples=0,max_rss=0,min_available=UINT64_MAX,min_commit=UINT64_MAX;std::string reason;
    void sample(){MEMORYSTATUSEX memory{};memory.dwLength=sizeof(memory);PERFORMANCE_INFORMATION info{};info.cb=sizeof(info);PROCESS_MEMORY_COUNTERS_EX process{};
        const bool ok=GlobalMemoryStatusEx(&memory) && GetPerformanceInfo(&info,sizeof(info)) && GetProcessMemoryInfo(GetCurrentProcess(),(PROCESS_MEMORY_COUNTERS*)&process,sizeof(process));
        std::lock_guard<std::mutex>lock(mutex);if(!ok){reason="guard_query_failed";abort=true;return;}
        if(!info.PageSize || info.CommitLimit<info.CommitTotal || uint64_t(info.CommitLimit)>UINT64_MAX/uint64_t(info.PageSize) || memory.ullAvailPhys>memory.ullTotalPhys){reason="guard_counter_invalid_or_overflow";abort=true;return;}
        const uint64_t headroom=uint64_t(info.CommitLimit-info.CommitTotal)*uint64_t(info.PageSize);
        ++samples;max_rss=std::max<uint64_t>(max_rss,process.WorkingSetSize);min_available=std::min<uint64_t>(min_available,memory.ullAvailPhys);min_commit=std::min(min_commit,headroom);
        if(memory.ullAvailPhys<reserve_bytes)reason="available_below_2GiB";else if(headroom<commit_reserve)reason="commit_headroom_below192MiB";else if(process.WorkingSetSize>14000000000ull)reason="owned_RSS_above14GB";if(!reason.empty())abort=true;
    }
    guard(){sample();worker=std::thread([this]{while(!stop){sample();std::this_thread::sleep_for(std::chrono::milliseconds(20));}});}
    ~guard(){stop=true;if(worker.joinable())worker.join();}
    void check(){if(abort)throw std::runtime_error("outer raw guard stopped operation");}
    json snapshot(){sample();std::lock_guard<std::mutex>lock(mutex);return{{"scope","external_acceptance_process_tree"},{"samples",samples},{"owned_resident_peak_bytes",max_rss},{"minimum_windows_available_bytes",min_available},{"minimum_system_commit_headroom_bytes",min_commit},{"guard_triggered",bool(abort)},{"reason",reason.empty()?json(nullptr):json(reason)}};}
};
static uint64_t bounded_unsigned(const json&value,uint64_t low,uint64_t high){
    require(value.is_number_integer(),"integer value required before narrowing");uint64_t n=0;
    if(value.is_number_unsigned())n=value.get<uint64_t>();else{const int64_t signed_value=value.get<int64_t>();require(signed_value>=0,"negative unsigned metadata");n=uint64_t(signed_value);}
    require(n>=low && n<=high,"numeric metadata out of reviewed bounds");return n;
}
struct geometry{DWORD block=0,depth=0;bool unbuffered=false,write_through=false;json original;};
static geometry geometry_for(const json&value,bool write,uint32_t alignment){require(value.is_object() && value.size()==6,"geometry must contain only6 effective fields, no mutable metrics");geometry g;g.original=value;g.block=DWORD(bounded_unsigned(value.at("block_bytes"),alignment,16*MiB));g.depth=DWORD(bounded_unsigned(value.at("queue_depth"),1,64));const auto mode=value.at("mode").get<std::string>();require(mode=="buffered" || mode=="unbuffered","explicit I/O mode");g.unbuffered=mode=="unbuffered";const auto durability=value.at("durability").get<std::string>();g.write_through=durability=="write_through_final_flush";
    require(bounded_unsigned(value.at("threads"),1,1)==1 && value.at("io_priority")=="normal" && g.block>=alignment && g.block<=16*MiB && g.block%alignment==0 && g.depth>=1 && g.depth<=64 && (write?(durability=="final_flush" || g.write_through):durability=="read_only"),"bounded exact selected geometry");return g;}
static void normal_io(HANDLE file){
    // Microsoft FILE_INFO_BY_HANDLE_CLASS documents FileIoPriorityHintInfo as SET-ONLY.
    // Set success is required. Driver honor is a hint, not an independently queried fact.
    // https://learn.microsoft.com/en-us/windows/win32/api/minwinbase/ne-minwinbase-file_info_by_handle_class
    alignas(8) FILE_IO_PRIORITY_HINT_INFO hint{};hint.PriorityHint=IoPriorityHintNormal;
    require(SetFileInformationByHandle(file,FileIoPriorityHintInfo,&hint,sizeof(hint)),"normal per-file I/O priority SET must succeed");
}
struct identity{DWORD volume=0,high=0,low=0;};
static identity identify(HANDLE h){BY_HANDLE_FILE_INFORMATION i{};require(GetFileInformationByHandle(h,&i),"file identity");return{i.dwVolumeSerialNumber,i.nFileIndexHigh,i.nFileIndexLow};}
static void cleanup_payload(const directory&dir,const identity&id,bool allow_own_sparse_write=false){handle h(CreateFileW((dir.canonical+L"owned-raw-payload.bin").c_str(),FILE_READ_ATTRIBUTES|DELETE,0,nullptr,OPEN_EXISTING,FILE_FLAG_OPEN_REPARSE_POINT,nullptr));require(h.h!=INVALID_HANDLE_VALUE,"closed own payload reopen for cleanup");dir.regular_owned(h.h,allow_own_sparse_write);const auto now=identify(h.h);require(now.volume==id.volume && now.high==id.high && now.low==id.low,"own payload identity changed; cleanup refused");FILE_DISPOSITION_INFO d{TRUE};require(SetFileInformationByHandle(h.h,FileDispositionInfo,&d,sizeof(d)),"own payload delete-on-close");}
struct aligned_pool{llama_storage::workspace_ticket ticket;unsigned char*data=nullptr;size_t bytes=0;aligned_pool(size_t n):ticket(llama_storage::shared_workspace().try_acquire(n+65536)),bytes(n){require(bool(ticket),"shared192MiB aligned pool reservation");data=(unsigned char*)VirtualAlloc(nullptr,n,MEM_RESERVE|MEM_COMMIT,PAGE_READWRITE);require(data!=nullptr,"aligned raw pool");}~aligned_pool(){if(data)VirtualFree(data,0,MEM_RELEASE);}};
struct transfer_result{json details;double wall=0,init=0,pre_read_idle=0;identity id;bool created=false;
    bool reserve_extents_attempted=false,reserve_extents_succeeded=false;DWORD reserve_extents_error=0;
    uint64_t reserve_extents_bytes=0;double reserve_extents_ms=0;
    bool presize_file_attempted=false,presize_file_succeeded=false;DWORD presize_file_error=0;
    uint64_t presize_file_bytes=0;double presize_file_ms=0;
    bool sparse_presize_attempted=false,sparse_presize_succeeded=false,sparse_presize_attributes_valid=false;
    DWORD sparse_presize_error=0,sparse_presize_file_attributes=0;double sparse_presize_ms=0;};
static json extent_metrics(const transfer_result &r){return {{"reserve_extents_attempted",r.reserve_extents_attempted},
    {"reserve_extents_succeeded",r.reserve_extents_succeeded},{"reserve_extents_error",r.reserve_extents_error},
    {"reserve_extents_bytes",r.reserve_extents_bytes},{"reserve_extents_ms",r.reserve_extents_ms}};}
static json presize_metrics(const transfer_result &r){return {{"presize_file_attempted",r.presize_file_attempted},
    {"presize_file_succeeded",r.presize_file_succeeded},{"presize_file_error",r.presize_file_error},
    {"presize_file_bytes",r.presize_file_bytes},{"presize_file_ms",r.presize_file_ms}};}
static json sparse_metrics(const transfer_result &r){return {{"sparse_presize_attempted",r.sparse_presize_attempted},
    {"sparse_presize_succeeded",r.sparse_presize_succeeded},{"sparse_presize_error",r.sparse_presize_error},{"sparse_presize_ms",r.sparse_presize_ms},
    {"sparse_presize_attributes_valid",r.sparse_presize_attributes_valid},{"sparse_presize_file_attributes",r.sparse_presize_file_attributes}};}
// Before IOCP association: event/OVERLAPPED/input stay alive until every accepted
// control completes or is cancelled AND drained. No sparse range/VDL operation.
static bool mark_sparse_guarded(HANDLE file,guard &outer,DWORD &error){
    handle event(CreateEventW(nullptr,TRUE,FALSE,nullptr));if(!event.h || event.h==INVALID_HANDLE_VALUE){error=GetLastError();return false;}
    FILE_SET_SPARSE_BUFFER sparse{};sparse.SetSparse=TRUE;OVERLAPPED ov{};ov.hEvent=event.h;DWORD transferred=0;
    const BOOL immediate=DeviceIoControl(file,FSCTL_SET_SPARSE,&sparse,sizeof(sparse),nullptr,0,&transferred,&ov);
    error=immediate?ERROR_SUCCESS:GetLastError();if(!immediate && error!=ERROR_IO_PENDING)return false;
    try{for(;;){
        if(GetOverlappedResult(file,&ov,&transferred,FALSE)){error=ERROR_SUCCESS;return true;}
        error=GetLastError();if(error!=ERROR_IO_INCOMPLETE){const DWORD failure=error;CancelIoEx(file,&ov);GetOverlappedResult(file,&ov,&transferred,TRUE);error=failure;return false;}
        outer.check();
        const DWORD waited=WaitForSingleObject(event.h,20);
        if(waited!=WAIT_OBJECT_0 && waited!=WAIT_TIMEOUT){const DWORD failure=GetLastError();CancelIoEx(file,&ov);GetOverlappedResult(file,&ov,&transferred,TRUE);error=failure;return false;}
    }}catch(...){CancelIoEx(file,&ov);GetOverlappedResult(file,&ov,&transferred,TRUE);throw;}
}
struct frame_geometry{uint64_t payload=0,table=0,footer=0;};
static frame_geometry checked_frame(const json&c,uint32_t alignment){
    require(c.is_object() && c.size()==3 && c.contains("size_id") && c.contains("physical_bytes") && c.contains("frame"),"framed case requires exactly size_id,physical_bytes,frame");
    const auto&f=c.at("frame");require(f.is_object() && f.size()==4 && f.contains("logical_bytes") && f.contains("integrity_chunk_bytes") && f.contains("leaf_count") && f.contains("alignment_bytes"),"exact4 framed descriptor fields required");
    const uint64_t logical=bounded_unsigned(f.at("logical_bytes"),0,80000000000ull),chunk=bounded_unsigned(f.at("integrity_chunk_bytes"),65536,64*MiB);
    require(!(chunk&(chunk-1)) && bounded_unsigned(f.at("alignment_bytes"),512,65536)==alignment && chunk%alignment==0,"framed chunk/alignment mismatch");
    const uint64_t leaves=logical/chunk+(logical%chunk!=0);require(bounded_unsigned(f.at("leaf_count"),0,1220704)==leaves,"framed leaf count mismatch");
    frame_geometry out;out.payload=((logical+alignment-1)/alignment)*alignment;out.table=((leaves*32+alignment-1)/alignment)*alignment;out.footer=alignment;
    require(out.payload<=80000000000ull-out.table && out.payload+out.table<=80000000000ull-out.footer && bounded_unsigned(c.at("physical_bytes"),0,80000000000ull)==out.payload+out.table+out.footer && out.table+out.footer<=MAXDWORD,"framed physical size mismatch/overflow");return out;
}
static void transfer(const directory&dir,uint64_t bytes,const geometry&g,const std::vector<unsigned char>&tile,guard&outer,double timeout,transfer_result&out,const frame_geometry*frame=nullptr,unsigned pre_read_idle_ms=0,bool reserve_extents=false,bool presize_file=false,bool sparse_presize=false){
    const bool write=g.original.at("durability")!="read_only";aligned_pool pool(size_t(g.block)*g.depth);
    // Same shared seed TILE/entropy, but phase resets per aligned raw I/O buffer.
    // Native tensor initialization resets per tensor. No whole-frame identity claim.
    const auto source_start=clock_type::now();for(DWORD i=0;i<g.depth;++i){size_t at=0;while(at<g.block){size_t n=std::min<size_t>(tile.size(),g.block-at);std::memcpy(pool.data+size_t(i)*g.block+at,tile.data(),n);at+=n;}}
    const double source_seconds=seconds(source_start);outer.check();const auto filename=dir.canonical+L"owned-raw-payload.bin";
    if(!write){const auto start=clock_type::now();handle init(CreateFileW(filename.c_str(),GENERIC_WRITE|FILE_READ_ATTRIBUTES|FILE_WRITE_ATTRIBUTES,0,nullptr,CREATE_NEW,FILE_FLAG_NO_BUFFERING|FILE_FLAG_SEQUENTIAL_SCAN|FILE_FLAG_OPEN_REPARSE_POINT,nullptr));require(init.h!=INVALID_HANDLE_VALUE,"raw read source CREATE_NEW");out.created=true;dir.regular_owned(init.h);out.id=identify(init.h);normal_io(init.h);
        for(uint64_t at=0;at<bytes;){outer.check();DWORD n=DWORD(std::min<uint64_t>(g.block,bytes-at)),written=0;require(WriteFile(init.h,pool.data,n,&written,nullptr) && written==n,"raw read source initialize");at+=n;}require(FlushFileBuffers(init.h),"raw read source initialization flush");init.close();out.init=seconds(start);}
    // Opt-in diagnostic ONLY: retain the original zero-idle arm and its timer.
    // Source init/flush/close is complete; no payload I/O is pending here.
    if(!write && pre_read_idle_ms){
        const auto started=clock_type::now(),deadline=started+std::chrono::milliseconds(pre_read_idle_ms);
        for(;;){outer.check();const auto now=clock_type::now();if(now>=deadline)break;
            std::this_thread::sleep_for(std::min(deadline-now,std::chrono::duration_cast<clock_type::duration>(std::chrono::milliseconds(20))));}
        out.pre_read_idle=seconds(started);
    }
    const auto wall_start=clock_type::now();handle file(CreateFileW(filename.c_str(),(write?GENERIC_WRITE:GENERIC_READ)|FILE_READ_ATTRIBUTES|FILE_WRITE_ATTRIBUTES,0,nullptr,write?CREATE_NEW:OPEN_EXISTING,FILE_FLAG_OVERLAPPED|FILE_FLAG_SEQUENTIAL_SCAN|FILE_FLAG_OPEN_REPARSE_POINT|(g.unbuffered?FILE_FLAG_NO_BUFFERING:0)|(g.write_through?FILE_FLAG_WRITE_THROUGH:0),nullptr));
    require(file.h!=INVALID_HANDLE_VALUE,"raw transfer exclusive open/create");if(write){out.created=true;out.id=identify(file.h);}dir.regular_owned(file.h);normal_io(file.h);const auto opened=identify(file.h);require(opened.volume==out.id.volume && opened.high==out.id.high && opened.low==out.id.low,"read source identity changed");
    if(write && sparse_presize){
        require(bytes>0 && bytes<=80000000000ull && bytes<=0x7fffffffffffffffull,"bounded known-size fresh sparse arm");
        out.sparse_presize_attempted=true;const auto started=clock_type::now();
        try{out.sparse_presize_succeeded=mark_sparse_guarded(file.h,outer,out.sparse_presize_error);}
        catch(...){out.sparse_presize_error=ERROR_OPERATION_ABORTED;out.sparse_presize_ms=seconds(started)*1000;throw;}
        out.sparse_presize_ms=seconds(started)*1000;
        FILE_ATTRIBUTE_TAG_INFO attributes{};
        if(GetFileInformationByHandleEx(file.h,FileAttributeTagInfo,&attributes,sizeof(attributes))){out.sparse_presize_attributes_valid=true;out.sparse_presize_file_attributes=attributes.FileAttributes;}
    }
    // Same ordering as the native writer when both optional diagnostics are set:
    // known EOF first, allocation-only second. Nothing sets valid-data length.
    if(write && (presize_file || sparse_presize)){
        require(bytes>0 && bytes<=80000000000ull && bytes<=0x7fffffffffffffffull,"bounded signed known-physical EOF presize");
        LARGE_INTEGER eof{};require(GetFileSizeEx(file.h,&eof) && eof.QuadPart==0,"fresh presize arm must begin with EOF0");
        FILE_END_OF_FILE_INFO length{};length.EndOfFile.QuadPart=static_cast<LONGLONG>(bytes);
        out.presize_file_attempted=true;out.presize_file_bytes=bytes;const auto started=clock_type::now();
        if(SetFileInformationByHandle(file.h,FileEndOfFileInfo,&length,sizeof(length)))out.presize_file_succeeded=true;
        else out.presize_file_error=GetLastError();
        out.presize_file_ms=seconds(started)*1000;
        require(GetFileSizeEx(file.h,&eof) && eof.QuadPart==(out.presize_file_succeeded?static_cast<LONGLONG>(bytes):0),"presize EOF outcome mismatch");outer.check();
    }
    if(write && reserve_extents){
        require(bytes>0 && bytes<=80000000000ull && bytes<=0x7fffffffffffffffull,"bounded signed known-physical extent reservation");
        const auto expected_eof=out.presize_file_succeeded?static_cast<LONGLONG>(bytes):0;
        LARGE_INTEGER eof{};require(GetFileSizeEx(file.h,&eof) && eof.QuadPart==expected_eof,"fresh extent arm EOF mismatch");
        FILE_ALLOCATION_INFO allocation{};allocation.AllocationSize.QuadPart=static_cast<LONGLONG>(bytes);
        out.reserve_extents_attempted=true;out.reserve_extents_bytes=bytes;const auto started=clock_type::now();
        if(SetFileInformationByHandle(file.h,FileAllocationInfo,&allocation,sizeof(allocation)))out.reserve_extents_succeeded=true;
        else out.reserve_extents_error=GetLastError();
        out.reserve_extents_ms=seconds(started)*1000;
        // Allocation reserves extents only. No EOF/VDL setter or privilege API.
        // Unsupported reservation falls through to the unchanged payload path.
        require(GetFileSizeEx(file.h,&eof) && eof.QuadPart==expected_eof,"extent reservation unexpectedly changed fresh EOF");outer.check();
    }
    handle port(CreateIoCompletionPort(file.h,nullptr,1,1));require(port.h!=nullptr,"raw completion port");
    std::unique_ptr<aligned_pool>metadata;
    if(frame){metadata=std::make_unique<aligned_pool>(size_t(frame->table+frame->footer));for(size_t at=0;at<metadata->bytes;){const size_t n=std::min(tile.size(),metadata->bytes-at);std::memcpy(metadata->data+at,tile.data(),n);at+=n;}}
    const double setup=seconds(wall_start);
    struct request{OVERLAPPED ov{};DWORD count=0;bool active=false;};std::array<request,64>requests{};uint64_t next=0,done=0,submissions=0,packets=0,sync=0,async=0,cancelled=0;size_t pending=0,peak=0;double api_seconds=0,wait_seconds=0,drain_seconds=0;const auto io_start=clock_type::now();
    auto drain=[&]{const auto start=clock_type::now();if(pending)CancelIoEx(file.h,nullptr);while(pending){DWORD n=0;ULONG_PTR key=0;OVERLAPPED*ov=nullptr;GetQueuedCompletionStatus(port.h,&n,&key,&ov,25);if(!ov)continue;auto it=std::find_if(requests.begin(),requests.begin()+g.depth,[&](const request&r){return &r.ov==ov;});if(it!=requests.begin()+g.depth && it->active){it->active=false;--pending;++cancelled;}}drain_seconds=seconds(start);};
    json segments=json::array();
    auto segment=[&](const char*name,uint64_t offset,uint64_t length,DWORD block,DWORD depth,unsigned char*buffer,size_t stride){
      if(!length)return;require(offset<=bytes && length<=bytes-offset && pending==0,"raw segment bounds/barrier");
      const auto started=clock_type::now();const uint64_t done_before=done,requests_before=submissions,packets_before=packets;uint64_t position=0;
      while(position<length || pending){outer.check();require(seconds(io_start)<=timeout,"finite raw transfer deadline");
        for(DWORD i=0;i<depth && position<length;++i)if(!requests[i].active){auto&r=requests[i];r.ov={};const uint64_t at=offset+position;r.ov.Offset=DWORD(at);r.ov.OffsetHigh=DWORD(at>>32);r.count=DWORD(std::min<uint64_t>(block,length-position));DWORD immediate=0;const auto start=clock_type::now();BOOL ok=write?WriteFile(file.h,buffer+size_t(i)*stride,r.count,&immediate,&r.ov):ReadFile(file.h,buffer+size_t(i)*stride,r.count,&immediate,&r.ov);const DWORD error=ok?ERROR_SUCCESS:GetLastError();api_seconds+=seconds(start);require(ok || error==ERROR_IO_PENDING,"raw request submission");r.active=true;++pending;++submissions;if(ok)++sync;else++async;peak=std::max(peak,pending);next+=r.count;position+=r.count;}
        DWORD completed=0;ULONG_PTR key=0;OVERLAPPED*ov=nullptr;const auto start=clock_type::now();BOOL ok=GetQueuedCompletionStatus(port.h,&completed,&key,&ov,25);const DWORD error=ok?ERROR_SUCCESS:GetLastError();wait_seconds+=seconds(start);if(!ov){require(!ok && error==WAIT_TIMEOUT,"raw unexpected completion result");continue;}auto it=std::find_if(requests.begin(),requests.begin()+g.depth,[&](const request&r){return &r.ov==ov;});require(it!=requests.begin()+g.depth && it->active,"raw completion identity");it->active=false;--pending;++packets;require(key==1 && ok && completed==it->count,"raw short/failed/unexpected-key completion");done+=completed;
      }require(done-done_before==length && submissions-requests_before==packets-packets_before,"raw segment byte/packet accounting");
      if(frame)segments.push_back({{"name",name},{"offset",offset},{"bytes",length},{"actual_completed_bytes",done-done_before},{"actual_requests",submissions-requests_before},{"actual_completion_packets",packets-packets_before},{"wall_seconds",seconds(started)}});
    };
    try{if(!frame)segment("sequential",0,bytes,g.block,g.depth,pool.data,g.block);
        else if(write){segment("payload",0,frame->payload,g.block,g.depth,pool.data,g.block);segment("table",frame->payload,frame->table,DWORD(frame->table),1,metadata->data,0);segment("footer",frame->payload+frame->table,frame->footer,DWORD(frame->footer),1,metadata->data+size_t(frame->table),0);}
        else{segment("table_footer",frame->payload,frame->table+frame->footer,DWORD(frame->table+frame->footer),1,metadata->data,0);segment("payload",0,frame->payload,g.block,g.depth,pool.data,g.block);}
    }catch(...){drain();out.details={{"completed",false},{"submitted_bytes",next},{"completed_bytes",done},{"io_requests",submissions},{"completion_packets",packets},{"pending_after_drain",pending},{"cancelled_drain_packets",cancelled},{"drain_seconds",drain_seconds},{"completed_segments",segments}};throw;}
    const double io_seconds=seconds(io_start);require(done==bytes && packets==submissions && pending==0,"finite byte/completion accounting");outer.check();double flush=0;if(write){const auto start=clock_type::now();require(FlushFileBuffers(file.h),"raw final durable flush");flush=seconds(start);}LARGE_INTEGER actual{};require(GetFileSizeEx(file.h,&actual) && uint64_t(actual.QuadPart)==bytes,"actual physical file length");const DWORD final_attributes=dir.regular_owned(file.h,write && sparse_presize);port.close();file.close();metadata.reset();out.wall=seconds(wall_start);outer.check();
    out.details={{"source_buffer_preparation_seconds_outside_timer",source_seconds},{"file_initialization_seconds_outside_timer",out.init},{"file_initialization_bytes_outside_timer",write?0:bytes},{"setup_seconds",setup},{"io_span_seconds",io_seconds},{"submit_api_seconds",api_seconds},{"completion_wait_seconds",wait_seconds},{"final_flush_seconds",write?json(flush):json(nullptr)},{"wall_seconds",out.wall},{"transferred_bytes",done},{"io_requests",submissions},{"completion_packets",packets},{"sync_accepted_requests",sync},{"async_accepted_requests",async},{"peak_outstanding",peak},{"pending_after_drain",pending},{"cancelled_drain_packets",cancelled},{"drain_seconds",drain_seconds},{"uncompressed",true},{"nonsparse",(final_attributes&FILE_ATTRIBUTE_SPARSE_FILE)==0},{"exclusive_handle",true},{"normal_io_priority_set_succeeded",true},{"normal_io_priority_query_supported",false},{"normal_io_priority_query_status","documented_set_only_not_queried"},{"normal_io_priority_honored_by_driver_independently_proven",false},{"raw_buffer_pattern_resets_per_request",true},{"native_pattern_resets_per_tensor",true},{"full_frame_byte_identity_claimed",false},{"hash_seconds",nullptr},{"hash_not_applicable_reason","Independent raw I/O does not hash payload"},{"deserialize_seconds",nullptr},{"deserialize_not_applicable_reason","Independent raw I/O does not parse native state"},{"logical_commit_seconds",nullptr},{"logical_commit_not_applicable_reason","No native logical state publication in raw baseline"}};
    out.details["completed"]=true;
    if(reserve_extents){out.details.update(extent_metrics(out));out.details["reserve_extents_scope"]="opt-in fresh WRITE FileAllocationInfo inside wall; READ preparation unchanged; no EOF/VDL/privileges; not original baseline";
        out.details["reserve_extents_eof_zero_before_payload"]=write?json(!out.presize_file_succeeded):json(nullptr);}
    if(presize_file || sparse_presize){out.details.update(presize_metrics(out));out.details["presize_file_scope"]="opt-in fresh WRITE FileEndOfFileInfo inside wall; no VDL/privileges; all payload writes and final flush retained; READ initialization unchanged";
        out.details["presize_file_eof_bytes_before_payload"]=write?json(out.presize_file_succeeded?bytes:0):json(nullptr);}
    if(sparse_presize){out.details.update(sparse_metrics(out));out.details["sparse_file_attribute"]=(final_attributes&FILE_ATTRIBUTE_SPARSE_FILE)!=0;}
    if(!write && pre_read_idle_ms){out.details["pre_read_idle_ms_requested"]=pre_read_idle_ms;out.details["pre_read_idle_seconds_actual_outside_timer"]=out.pre_read_idle;
        out.details["pre_read_idle_scope"]="diagnostic only, after source initialize/flush/close and before timed open; guard active; no power-state cause established";}
    if(frame){out.details["segments"]=segments;out.details["payload_bytes"]=frame->payload;out.details["metadata_table_bytes"]=frame->table;out.details["metadata_footer_bytes"]=frame->footer;}
}
static std::string as_hash(const json&j){const auto s=j.get<std::string>();require(s.size()==64 && s.find_first_not_of("0123456789abcdef")==std::string::npos,"lowercase SHA256 required");return s;}
int main(int argc,char**argv){
    json summary={{"schema",1},{"scope","Independent finite raw CPU/storage baseline; no model/GPU or95percent acceptance"},{"samples",json::array()}};std::unique_ptr<directory>owned;bool execute=false,reserve_extents=false,presize_file=false,sparse_presize=false;
    try{
        fs::path config_path,output;std::string selected_case="all",direction="both",access_pattern="sequential";int repeats=3;unsigned pre_read_idle_ms=0;
        for(int i=1;i<argc;++i){const std::string a=argv[i];if(a=="--help"){std::cout<<"--config <reviewedD.json> --output <freshDdir> [--case small|medium|large|all] [--direction read|write|both] [--repeats 1..3 (default3)] [--access-pattern sequential|framed_metadata_first_v1] [--pre-read-idle-ms 0..1000] [--reserve-extents] [--presize-file] [--sparse-presize] [--execute]\nDefault validates only; no payload files without --execute.\n";return 0;}if(a=="--execute"){execute=true;continue;}if(a=="--reserve-extents"){require(!reserve_extents,"duplicate --reserve-extents");reserve_extents=true;continue;}if(a=="--presize-file"){require(!presize_file,"duplicate --presize-file");presize_file=true;continue;}if(a=="--sparse-presize"){require(!sparse_presize,"duplicate --sparse-presize");sparse_presize=true;continue;}require(i+1<argc,"option value required");const std::string v=argv[++i];if(a=="--config")config_path=fs::absolute(fs::u8path(v));else if(a=="--output")output=fs::absolute(fs::u8path(v));else if(a=="--case")selected_case=v;else if(a=="--direction")direction=v;else if(a=="--access-pattern")access_pattern=v;else if(a=="--pre-read-idle-ms"){require(!v.empty() && v.size()<=4,"bounded pre-read idle integer");unsigned parsed=0;for(char c:v){require(c>='0' && c<='9',"pre-read idle digits only");parsed=parsed*10+unsigned(c-'0');require(parsed<=1000,"pre-read idle exceeds1000ms");}pre_read_idle_ms=parsed;}else if(a=="--repeats"){require(!v.empty() && v.size()<=1 && v[0]>='1' && v[0]<='3',"repeats must be a single digit 1..3 (per-repeat fresh runs use 1)");repeats=v[0]-'0';}else throw std::runtime_error("unknown option");}
        require(!config_path.empty() && !output.empty() && output.root_name()==L"D:" && !fs::exists(output) && repeats>=1 && repeats<=3 && (selected_case=="all" || selected_case=="small" || selected_case=="medium" || selected_case=="large") && (direction=="both" || direction=="read" || direction=="write"),"fresh D output/config, explicit valid case/direction and bounded repeats 1..3 required");
        require(access_pattern=="sequential" || access_pattern=="framed_metadata_first_v1","unknown raw access pattern"); const bool framed=access_pattern=="framed_metadata_first_v1";
        auto control=llama_storage::shared_workspace().try_acquire(8*MiB);require(bool(control),"bounded config/descriptor/guard metadata ticket");guard outer;outer.check();directory source_parent(config_path.parent_path()),parent(output.parent_path());volume_facts facts(parent);
        const auto config_bytes=small_file(config_path,16*1024);std::vector<std::set<std::string>>object_keys;
        const auto cfg=json::parse(config_bytes.begin(),config_bytes.end(),[&](int depth,json::parse_event_t event,json&parsed){require(depth<=8,"bounded config nesting");if(event==json::parse_event_t::object_start)object_keys.emplace_back();else if(event==json::parse_event_t::key){require(!object_keys.empty() && object_keys.back().insert(parsed.get<std::string>()).second,"duplicate reviewed config key");}else if(event==json::parse_event_t::object_end){require(!object_keys.empty(),"config parser object stack");object_keys.pop_back();}return true;});require(cfg.at("schema")==1,"reviewed configschema1");const auto profile=cfg.at("profile");
        require(profile.at("volume_identity_sha256")==hash_bytes(facts.id.data(),facts.id.size()) && profile.at("alignment_bytes")==facts.alignment && profile.at("logical_sector_bytes")==facts.logical && profile.at("physical_sector_bytes")==facts.physical && bounded_unsigned(profile.at("revision"),1,0x10000000000000ull)>0,"reviewed effective profile must match actual volume/sectors");
        bounded_unsigned(profile.at("alignment_bytes"),1,65536);bounded_unsigned(profile.at("logical_sector_bytes"),1,65536);bounded_unsigned(profile.at("physical_sector_bytes"),1,65536);
        json stable;for(const char*k:{"volume_identity_sha256","revision","alignment_bytes","logical_sector_bytes","physical_sector_bytes","directions"})stable[k]=profile.at(k);const auto canonical=stable.dump();require(profile.at("profile_sha256")==hash_bytes(canonical.data(),canonical.size()),"canonical effective geometry/profile hash");
        const geometry writes=geometry_for(profile.at("directions").at("save"),true,facts.alignment),reads=geometry_for(profile.at("directions").at("restore"),false,facts.alignment);
        const fs::path seed_path=fs::absolute(fs::u8path(cfg.at("seed_tile").at("path").get<std::string>()));directory seed_parent(seed_path.parent_path());handle seed_pin(CreateFileW(seed_path.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_FLAG_OPEN_REPARSE_POINT,nullptr));require(seed_pin.h!=INVALID_HANDLE_VALUE,"immutable shared seed pin");const auto tile=small_file(seed_path,MiB);const auto tile_sha=hash_bytes(tile.data(),tile.size());require(tile.size()%34==0 && tile_sha==as_hash(cfg.at("seed_tile").at("sha256")),"exact immutable VALIDQ8 tile hash/period");for(size_t i=0;i<tile.size();i+=34){uint16_t scale=0;std::memcpy(&scale,tile.data()+i,2);require((scale&0x7c00)!=0x7c00,"Q8 tile scale must be finite");}
        std::array<uint64_t,256>histogram{};for(auto b:tile)++histogram[b];double entropy=0;for(auto n:histogram)if(n){const double probability=double(n)/tile.size();entropy-=probability*std::log2(probability);}require(entropy>=7.0,"shared Q8 seed tile entropy below reviewed floor");
        require(cfg.at("cases").is_array() && cfg.at("cases").size()>=1 && cfg.at("cases").size()<=3,"one filtered or three actual size cases required");std::array<bool,3>seen{};for(const auto&c:cfg.at("cases")){const auto id=c.at("size_id").get<std::string>();const size_t index=id=="small"?0:id=="medium"?1:id=="large"?2:3;require(index<3 && !seen[index],"unique size identifiers");seen[index]=true;const uint64_t low=index==0?80*MiB:index==1?(4*1024*MiB)/5:3000000000ull,high=index==0?128*MiB:index==1?(5*1024*MiB)/4:80000000000ull;const uint64_t n=bounded_unsigned(c.at("physical_bytes"),low,high);require(n>=low && n<=high && n%facts.alignment==0 && facts.free>n+256*MiB,"actual aligned three-size physical lengths and disk reserve");if(framed)checked_frame(c,facts.alignment);else require(!c.contains("frame"),"frame descriptor requires explicit framed access arm");}
        if(selected_case=="all")require(seen[0]&&seen[1]&&seen[2],"all-size selection requires all3 actual sizes");else require(seen[selected_case=="small"?0:selected_case=="medium"?1:2],"filtered actual size missing");
        summary["sparse_presize_diagnostic_requested"]=sparse_presize;summary["sparse_presize_scope"]="opt-in freshWRITE sparse control before IOCP then exactEOF inside clock; everybytewritten; noVDL/SetZeroData/privileges; no baseline replacement";summary["presize_file_diagnostic_requested"]=presize_file;summary["presize_file_scope"]="opt-in WRITE-only exact EOF inside clock; READ initialization unchanged; no VDL/privileges; matched native arm required; no baseline replacement";summary["reserve_extents_diagnostic_requested"]=reserve_extents;summary["reserve_extents_scope"]="opt-in WRITE-only allocation inside clock; READ initialization unchanged; requires matched native arm; no baseline replacement";summary["pre_read_idle_ms_requested"]=pre_read_idle_ms;if(pre_read_idle_ms)summary["pre_read_idle_seconds_actual_outside_timer"]=json::array();summary["pre_read_idle_scope"]="opt-in read-only diagnostic outside clock; zero default; does not replace historical zero-idle denominator";summary["prepared_only"]=!execute;summary["actual_filesystem"]=facts.filesystem;summary["actual_bus_type"]=facts.bus;summary["actual_logical_sector_bytes"]=facts.logical;summary["actual_physical_sector_bytes"]=facts.physical;summary["actual_alignment_bytes"]=facts.alignment;summary["capacity_free_bytes_at_prepare"]=facts.free;summary["outer_guard_at_prepare"]=outer.snapshot();summary["config_sha256"]=hash_bytes(config_bytes.data(),config_bytes.size());summary["effective_profile"]=profile;summary["seed_tile_sha256"]=tile_sha;summary["seed_tile_bytes"]=tile.size();summary["seed_tile_entropy_bits_per_byte"]=entropy;summary["cases_requested"]=cfg.at("cases");summary["selected_case"]=selected_case;summary["selected_direction"]=direction;summary["repeats_per_case_direction"]=repeats;summary["full18sample_matrix_requested"]=selected_case=="all" && direction=="both";summary["pattern_scope"]="Same immutable tile/entropy; per-raw-buffer phase reset differs from native per-tensor reset; metadata/footer differ; no full-frame byte identity";
        if(framed)summary["access_pattern"]=access_pattern;
        if(!execute){std::cout<<summary.dump(2)<<'\n';return 0;}
        wchar_t executable[32768]{};const DWORD executable_length=GetModuleFileNameW(nullptr,executable,32768);require(executable_length>0 && executable_length<32768,"bounded own executable name");const auto exe_sha=hash_metadata_file(fs::path(executable),64*MiB),source_sha=hash_metadata_file(fs::absolute(fs::u8path(__FILE__)),MiB);
        summary["tool_binary_sha256"]=exe_sha;summary["tool_source_sha256"]=source_sha;summary["argv"]=json::array();for(int i=0;i<argc;++i)summary["argv"].push_back(argv[i]);
        require(CreateDirectoryW(output.c_str(),nullptr),"CREATE_NEW fixture directory");owned=std::make_unique<directory>(output);const auto command=summary;atomic_json(*owned,L"command-receipt.json",command);const auto command_text=command.dump(2)+"\n";const auto command_sha=hash_bytes(command_text.data(),command_text.size());
        for(const auto&c:cfg.at("cases")){const auto id=c.at("size_id").get<std::string>();if(selected_case!="all" && selected_case!=id)continue;const uint64_t bytes=c.at("physical_bytes");for(bool write:{true,false}){if((direction=="read" && write)||(direction=="write" && !write))continue;const auto&g=write?writes:reads;
            for(int repeat=1;repeat<=repeats;++repeat){outer.check();transfer_result result;bool cleaned=false;const std::string label=id+"-"+(write?"write":"read")+"-"+std::to_string(repeat);try{frame_geometry layout;if(framed)layout=checked_frame(c,facts.alignment);transfer(*owned,bytes,g,tile,outer,120,result,framed?&layout:nullptr,pre_read_idle_ms,reserve_extents,presize_file,sparse_presize);if(!write && pre_read_idle_ms)summary["pre_read_idle_seconds_actual_outside_timer"].push_back(result.pre_read_idle);const auto guards=outer.snapshot();require(!guards.at("guard_triggered").get<bool>(),"guard cannot qualify");const std::wstring glabel=fs::u8path(label+"-guard.json").wstring();atomic_json(*owned,glabel,guards);const auto guard_text=guards.dump(2)+"\n";
                json contract={{"file_lifecycle",write?"fresh_create_new":"existing_initialized_generation"},{"access_pattern",framed?(write?"finite_single_pass_framed_payload_then_table_footer_v1":"finite_single_pass_framed_metadata_first_v1"):"finite_single_pass"},{"initialization_scope",write?"none_before_timer":"preinitialized_before_timer"},{"initialization_bytes",write?0:bytes},{"initialization_seconds",result.init},{"timing_scope","end_to_end_finite_transfer"},{"includes_open_create_setup",true},{"includes_final_flush",write},{"cache_state",g.unbuffered?"unbuffered":"buffered_cold"},{"data_pattern","incompressible_seeded"},{"data_pattern_sha256",tile_sha}};
                if(!write && pre_read_idle_ms){contract["pre_read_idle_ms_requested"]=pre_read_idle_ms;contract["pre_read_idle_seconds_actual_outside_timer"]=result.pre_read_idle;contract["pre_read_idle_scope"]="explicit diagnostic after initialized-source close and before timed open; not a silent denominator replacement";}
                if(reserve_extents && write){contract["reserve_extents_requested"]=true;contract["reserve_extents_method"]="FileAllocationInfo_known_physical_inside_timer_no_EOF_no_VDL";}
                if((presize_file || sparse_presize) && write){contract["presize_file_requested"]=true;contract["presize_file_method"]="FileEndOfFileInfo_known_physical_inside_timer_no_VDL";}
                if(sparse_presize && write){contract["sparse_presize_requested"]=true;contract["sparse_presize_method"]="FSCTL_SET_SPARSE_private_event_then_exactEOF_inside_timer_allbyteswritten";}
                json raw={{"schema",1},{"kind","independent_raw_storage"},{"implementation_family","independent_win32_fileio"},{"independent_from_runtime_engine",true},{"tool_binary_sha256",exe_sha},{"tool_source_sha256",source_sha},{"volume_identity_sha256",profile.at("volume_identity_sha256")},{"profile_revision",profile.at("revision")},{"alignment_bytes",facts.alignment},{"logical_sector_bytes",facts.logical},{"physical_sector_bytes",facts.physical},{"direction",write?"save":"restore"},{"geometry",g.original},{"physical_file_bytes",bytes},{"transferred_bytes",bytes},{"wall_seconds",result.wall},{"decimal_MBps",double(bytes)/result.wall/1e6},{"io_contract",contract},{"command_receipt_sha256",command_sha},{"outer_guard_receipt_sha256",hash_bytes(guard_text.data(),guard_text.size())},{"minimum_windows_available_bytes",guards.at("minimum_windows_available_bytes")},{"minimum_system_commit_headroom_bytes",guards.at("minimum_system_commit_headroom_bytes")},{"owned_resident_peak_bytes",guards.at("owned_resident_peak_bytes")},{"guard_triggered",false}};
                if(reserve_extents)raw.update(extent_metrics(result));if(presize_file || sparse_presize)raw.update(presize_metrics(result));if(sparse_presize){raw.update(sparse_metrics(result));raw["sparse_file_attribute"]=result.details.at("sparse_file_attribute");}
                if(framed){raw["frame_descriptor"]=c.at("frame");raw["segments"]=result.details.at("segments");}
                atomic_json(*owned,fs::u8path(label+"-raw.json").wstring(),raw);atomic_json(*owned,fs::u8path(label+"-detail.json").wstring(),result.details);cleanup_payload(*owned,result.id,write && sparse_presize);cleaned=true;summary["samples"].push_back({{"case",id},{"direction",write?"save":"restore"},{"repeat",repeat},{"raw_receipt",label+"-raw.json"},{"details_receipt",label+"-detail.json"},{"payload_removed",true},{"raw",raw}});atomic_json(*owned,L"results.json",summary);
            }catch(const std::exception&failure){result.details["completed"]=false;if(reserve_extents)result.details.update(extent_metrics(result));if(presize_file || sparse_presize)result.details.update(presize_metrics(result));if(sparse_presize)result.details.update(sparse_metrics(result));result.details["error"]=failure.what();result.details["owned_payload_created"]=result.created;if(result.created && !cleaned){try{cleanup_payload(*owned,result.id,write && sparse_presize);cleaned=true;}catch(const std::exception&cleanup_failure){result.details["cleanup_error"]=cleanup_failure.what();}}result.details["payload_removed"]=cleaned;atomic_json(*owned,fs::u8path(label+"-failed-detail.json").wstring(),result.details);throw;}}
        }}summary["completed"]=true;summary["selected_scope_completed"]=true;summary["full18sample_matrix_completed"]=selected_case=="all" && direction=="both" && summary["samples"].size()==18;summary["workspace"]= {{"limit_bytes",llama_storage::shared_workspace().snapshot().limit_bytes},{"peak_reserved_bytes",llama_storage::shared_workspace().snapshot().peak_reserved_bytes}};summary["guard"]=outer.snapshot();atomic_json(*owned,L"results.json",summary);std::cout<<"Selected independent raw cases complete; full18matrix="<<summary["full18sample_matrix_completed"]<<"; no runtime95% or GPU/model claim.\n";return 0;
    }catch(const std::exception&e){summary["completed"]=false;summary["error"]=e.what();if(owned){try{atomic_json(*owned,L"results.json",summary);}catch(...){}}std::cerr<<e.what()<<'\n';return 1;}
}
