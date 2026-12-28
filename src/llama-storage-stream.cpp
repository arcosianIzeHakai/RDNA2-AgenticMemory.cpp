#include "llama-storage-stream.h"
#include "llama-storage-integrity.h"
#include "llama-storage-status.h"
#include "llama-storage-standalone.h"
#include <cstdlib>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winioctl.h>
#include <psapi.h>
#endif

namespace llama_storage {
namespace {
constexpr uint64_t mib=1024ull*1024;
uint64_t read_limit_env(const char * name, uint64_t fallback = 0ull) noexcept {
    const char * raw = std::getenv(name);
    if (!raw || !*raw) return fallback;
    uint64_t val = 0;
    for (const unsigned char * p = reinterpret_cast<const unsigned char *>(raw); *p; ++p) {
        if (*p < '0' || *p > '9') return fallback;
        const uint64_t digit = uint64_t(*p - '0');
        if (val > (UINT64_MAX - digit) / 10ull) return fallback;
        val = val * 10ull + digit;
    }
    return val;
}
std::mutex budget_mutex;
std::condition_variable budget_changed;
#ifdef LLAMA_STORAGE_TESTING
std::atomic<bool> test_stop_after_accept{false};
std::atomic<void (*)(void *)> test_ready_wait_callback{nullptr};
std::atomic<void *> test_ready_wait_data{nullptr};
#endif
#ifdef _WIN32
constexpr uint64_t idle_ring_metadata_bytes=sizeof(workspace_ticket)+sizeof(void*)+sizeof(size_t);
#else
constexpr uint64_t idle_ring_metadata_bytes=0;
#endif
uint64_t reserved=stream_status_baseline_bytes+idle_ring_metadata_bytes,peak_reserved=reserved;
#ifdef _WIN32
struct idle_ring_block {
    workspace_ticket ticket;
    unsigned char * data=nullptr;
    size_t bytes=0;
    // Declared after budget_mutex/CV: they outlive this destructor and ticket.
    // Normal library shutdown already requires all storage workers drained.
    ~idle_ring_block(){if(data)VirtualFree(data,0,MEM_RELEASE);}
};
static_assert(sizeof(idle_ring_block)==idle_ring_metadata_bytes,"charge complete idle-ring metadata");
idle_ring_block idle_ring;
#endif

bool memory_allows(uint64_t reservation) noexcept {
#ifdef _WIN32
    MEMORYSTATUSEX memory={};memory.dwLength=sizeof(memory);
    PROCESS_MEMORY_COUNTERS process={};process.cb=sizeof(process);
    PERFORMANCE_INFORMATION commit={};commit.cb=sizeof(commit);
    return GlobalMemoryStatusEx(&memory) && GetProcessMemoryInfo(GetCurrentProcess(),&process,sizeof(process)) &&
        GetPerformanceInfo(&commit,sizeof(commit)) && reservation<=workspace_limit_bytes &&
        (read_limit_env("LLAMA_RAM_FLOOR_BYTES")==0 || (read_limit_env("LLAMA_RAM_FLOOR_BYTES")<=UINT64_MAX-reservation && memory.ullAvailPhys>=read_limit_env("LLAMA_RAM_FLOOR_BYTES")+reservation)) &&
        (read_limit_env("LLAMA_RAM_CEILING_BYTES")==0 || (read_limit_env("LLAMA_RAM_CEILING_BYTES")>=reservation && process.WorkingSetSize<=read_limit_env("LLAMA_RAM_CEILING_BYTES")-reservation)) &&
        commit.CommitLimit>=commit.CommitTotal && (commit.CommitLimit-commit.CommitTotal)<=UINT64_MAX/(commit.PageSize?uint64_t(commit.PageSize):1ull) &&
        (commit.CommitLimit-commit.CommitTotal)*uint64_t(commit.PageSize)>=reservation &&
        ((commit.CommitLimit-commit.CommitTotal)*uint64_t(commit.PageSize))-reservation>=read_limit_env("LLAMA_COMMIT_FLOOR_BYTES");
#else
    (void)reservation;return true;
#endif
}
bool aborted(llama_storage_abort_callback callback,void * data) noexcept {
    try{return callback&&callback(data);}catch(...){return true;}
}
thread_local bool wait_scope_active=false;
thread_local std::chrono::steady_clock::time_point wait_scope_deadline{};
}

workspace & shared_workspace() noexcept {static workspace instance;return instance;}
workspace_wait_scope::workspace_wait_scope(std::chrono::milliseconds budget) :
    previous_active_(wait_scope_active),previous_deadline_(wait_scope_deadline) {
    wait_scope_active=true;
    wait_scope_deadline=std::chrono::steady_clock::now()+budget;
}
workspace_wait_scope::~workspace_wait_scope() {
    wait_scope_active=previous_active_;
    wait_scope_deadline=previous_deadline_;
}
#ifdef LLAMA_STORAGE_TESTING
void test_cancel_next_accepted_submission() noexcept {test_stop_after_accept.store(true,std::memory_order_release);}
void test_before_next_ready_wait(void (*callback)(void *),void *data) noexcept {
    test_ready_wait_data.store(data,std::memory_order_release);
    test_ready_wait_callback.store(callback,std::memory_order_release);
}
#endif
workspace_ticket workspace::try_acquire(uint64_t bytes) noexcept {
    if(!bytes || bytes>workspace_limit_bytes)return {};
    std::unique_lock<std::mutex> lock(budget_mutex);
    // The OS-headroom probe protects multi-MiB transfer rings and staging pools.
    // Sub-MiB metadata reservations cannot move host memory materially, and at
    // the 512 MiB physical floor or the resident ceiling they are the difference
    // between a working checkpoint and a lost one, so admit them on the budget
    // account alone. The I/O loops keep their own memory_allows(0) guard.
    constexpr uint64_t guarded_min_bytes=1024*1024;
    auto admitted=[&]{return bytes<=workspace_limit_bytes-reserved &&
            (bytes<guarded_min_bytes || memory_allows(reserved+bytes));};
    if(!admitted()){
#ifdef _WIN32
        // Reclaim idle memory BEFORE refusal. Keep the same mutex through the
        // free/accounting transition; never recursively call ticket.reset().
        if(idle_ring.data && VirtualFree(idle_ring.data,0,MEM_RELEASE)){
            if(idle_ring.ticket.bytes_!=idle_ring.bytes || idle_ring.bytes>reserved)std::terminate();
            reserved-=idle_ring.bytes;idle_ring.ticket.bytes_=0;idle_ring.data=nullptr;idle_ring.bytes=0;
            budget_changed.notify_all();
        }
#endif
        // A request scope converts a transient refusal into a bounded wait.
        // Holders release through ticket.reset() and notify budget_changed.
        while(!admitted() && wait_scope_active && std::chrono::steady_clock::now()<wait_scope_deadline){
            budget_changed.wait_for(lock,std::chrono::milliseconds(20));
        }
        if(!admitted())return {};
    }
    reserved+=bytes;peak_reserved=std::max(peak_reserved,reserved);return workspace_ticket(bytes);
}
workspace_ticket workspace::acquire(uint64_t bytes,llama_storage_abort_callback callback,void * data) noexcept {
    if(!bytes || bytes>workspace_limit_bytes)return {};
    while(!aborted(callback,data)){
        auto ticket=try_acquire(bytes);if(ticket)return ticket;
        std::unique_lock<std::mutex> lock(budget_mutex);budget_changed.wait_for(lock,std::chrono::milliseconds(20));
    }
    return {};
}
workspace_stats workspace::snapshot() const noexcept {
    std::lock_guard<std::mutex> lock(budget_mutex);return {workspace_limit_bytes,reserved,peak_reserved};
}
workspace_ticket::~workspace_ticket(){reset();}
void workspace_ticket::reset() noexcept {
    if(!bytes_)return;
    {std::lock_guard<std::mutex> lock(budget_mutex);if(bytes_>reserved)std::terminate();reserved-=bytes_;bytes_=0;}
    budget_changed.notify_all();
}

#ifdef _WIN32
namespace {
namespace fs=std::filesystem;
namespace integrity=llama_storage_integrity;
using steady=std::chrono::steady_clock;
constexpr uint64_t maximum_file_bytes=maximum_file_offset;
constexpr uint64_t frame_magic=0x314b524d54534c4cull;
double ms(steady::time_point from){return std::chrono::duration<double,std::milli>(steady::now()-from).count();}
uint64_t monotonic_ns(steady::time_point t){return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count());}
uint64_t rounded(uint64_t value,uint64_t alignment){if(!alignment || value>maximum_file_bytes-(alignment-1))throw std::runtime_error("storage aligned size overflow");return (value+alignment-1)/alignment*alignment;}
void put64(unsigned char*p,uint64_t n){for(unsigned i=0;i<8;++i)p[i]=(unsigned char)(n>>(8*i));}
uint64_t get64(const unsigned char*p){uint64_t n=0;for(unsigned i=0;i<8;++i)n|=uint64_t(p[i])<<(8*i);return n;}
void require(bool ok,const char*message){if(!ok)throw std::runtime_error(message);}
uint32_t normal_io_priority(HANDLE file)noexcept{
    alignas(8) FILE_IO_PRIORITY_HINT_INFO hint={};hint.PriorityHint=IoPriorityHintNormal;
    if(SetFileInformationByHandle(file,FileIoPriorityHintInfo,&hint,sizeof(hint)))return 0;
    const DWORD error=GetLastError();
    // An unsupported scheduling hint must not turn a valid cache into a miss.
    // Report its actual availability instead of claiming the driver honored it.
    std::fprintf(stderr,"llama_storage_stream: normal file I/O hint unavailable (Win32 %lu); retaining current scheduling\n",(unsigned long)error);
    return error?error:ERROR_GEN_FAILURE;
}
struct win_handle {
    HANDLE value=INVALID_HANDLE_VALUE;
    win_handle()=default;explicit win_handle(HANDLE h):value(h){}
    ~win_handle(){close();}
    void close()noexcept{if(value && value!=INVALID_HANDLE_VALUE)CloseHandle(value);value=INVALID_HANDLE_VALUE;}
    win_handle(const win_handle&)=delete;win_handle&operator=(const win_handle&)=delete;
};
struct directory_pin {
    std::wstring name;
    std::vector<std::unique_ptr<win_handle>> ancestors;
    explicit directory_pin(const fs::path &input){
        auto native_input=input;native_input.make_preferred();
        std::vector<wchar_t> full(32768);const DWORD n=GetFullPathNameW(native_input.c_str(),DWORD(full.size()),full.data(),nullptr);
        require(n && n<full.size(),"cannot resolve storage directory");std::wstring path(full.data(),n);
        if(path.size()>=7 && path.compare(0,4,L"\\\\?\\")==0 && path[5]==L':')path.erase(0,4);
        std::replace(path.begin(),path.end(),L'/',L'\\');while(path.size()>3 && path.back()==L'\\' && path[path.size()-2]!=L'}')path.pop_back();
        size_t root_length=path.size()>=3 && path[1]==L':' && path[2]==L'\\'?3:0;
        if(!root_length && path.size()>12 && CompareStringOrdinal(path.data(),11,L"\\\\?\\Volume{",11,TRUE)==CSTR_EQUAL){const auto close=path.find(L"}\\");if(close!=std::wstring::npos)root_length=close+2;}
        require(root_length && root_length<=path.size(),"absolute local storage directory required");
        for(size_t end=root_length;;){
            const auto component=path.substr(0,end);
            const auto native_component=root_length==3?L"\\\\?\\"+component:component;
            auto pin=std::make_unique<win_handle>(CreateFileW(native_component.c_str(),FILE_READ_ATTRIBUTES,
                        FILE_SHARE_READ|FILE_SHARE_WRITE,nullptr,OPEN_EXISTING,FILE_FLAG_BACKUP_SEMANTICS|FILE_FLAG_OPEN_REPARSE_POINT,nullptr));
            FILE_ATTRIBUTE_TAG_INFO tag={};require(pin->value!=INVALID_HANDLE_VALUE && GetFileInformationByHandleEx(pin->value,FileAttributeTagInfo,&tag,sizeof(tag)) &&
                    (tag.FileAttributes&FILE_ATTRIBUTE_DIRECTORY) && !(tag.FileAttributes&FILE_ATTRIBUTE_REPARSE_POINT),"storage ancestor unavailable or reparse point");
            ancestors.push_back(std::move(pin));if(end==path.size())break;
            const auto next=path.find(L'\\',end+(end==root_length?0:1));end=next==std::wstring::npos?path.size():next;
        }
        const DWORD count=GetFinalPathNameByHandleW(ancestors.back()->value,full.data(),DWORD(full.size()),FILE_NAME_NORMALIZED|VOLUME_NAME_GUID);
        require(count && count<full.size(),"cannot pin storage volume identity");name.assign(full.data(),count);if(name.back()!=L'\\')name+=L'\\';
    }
};
bool same_prefix(const std::wstring &value,const std::wstring &prefix){return value.size()>=prefix.size() && CompareStringOrdinal(value.data(),int(prefix.size()),prefix.data(),int(prefix.size()),TRUE)==CSTR_EQUAL;}
std::wstring leaf_name(const fs::path &path){const auto name=path.filename().wstring();require(!name.empty() && name!=L"." && name!=L".." && name.find_first_of(L"\\/:\"") == std::wstring::npos && name.back()!=L'.' && name.back()!=L' ',"unsafe storage leaf name");return name;}
void validate_file(HANDLE file,const std::wstring &folder){
    FILE_ATTRIBUTE_TAG_INFO tag={};std::vector<wchar_t> buffer(32768);const DWORD n=GetFinalPathNameByHandleW(file,buffer.data(),DWORD(buffer.size()),FILE_NAME_NORMALIZED|VOLUME_NAME_GUID);
    require(n && n<buffer.size() && GetFileInformationByHandleEx(file,FileAttributeTagInfo,&tag,sizeof(tag)) && !(tag.FileAttributes&(FILE_ATTRIBUTE_DIRECTORY|FILE_ATTRIBUTE_REPARSE_POINT)),"storage file is not a pinned regular generation");
    const std::wstring name(buffer.data(),n);require(same_prefix(name,folder) && name.find(L'\\',folder.size())==std::wstring::npos,"storage generation escaped pinned directory");
}
void dispose(HANDLE file)noexcept{if(file!=INVALID_HANDLE_VALUE && file){FILE_DISPOSITION_INFO info={TRUE};SetFileInformationByHandle(file,FileDispositionInfo,&info,sizeof(info));}}
void rename_owned(HANDLE file,const std::wstring &target){
    auto name=target;if(name.compare(0,4,L"\\\\?\\")==0)name[1]=L'?';
    std::vector<unsigned char> storage(sizeof(FILE_RENAME_INFO)+(name.size()+1)*2);auto*info=reinterpret_cast<FILE_RENAME_INFO*>(storage.data());
    info->ReplaceIfExists=FALSE;info->RootDirectory=nullptr;info->FileNameLength=DWORD(name.size()*2);std::memcpy(info->FileName,name.data(),name.size()*2);
    require(SetFileInformationByHandle(file,FileRenameInfo,info,DWORD(storage.size()))!=FALSE,"storage owned generation rename failed");
}
struct aligned_bytes {
    workspace_ticket reservation;unsigned char * data=nullptr;size_t bytes=0;bool reusable=false,reused=false,pin_attempted=false,pinned=false;
    staging_unregister_callback unregister_staging=nullptr;
    static size_t allocation_size(size_t size){SYSTEM_INFO system={};GetSystemInfo(&system);const size_t page=system.dwPageSize;require(page && size<=workspace_limit_bytes-(page-1),"aligned storage allocation overflow");return (size+page-1)/page*page;}
    explicit aligned_bytes(size_t size,bool reuse_ring=false):bytes(allocation_size(size)),reusable(reuse_ring && bytes<=64*mib){
        if(reusable){std::lock_guard<std::mutex>lock(budget_mutex);
            if(idle_ring.data && idle_ring.bytes==bytes && memory_allows(reserved)){
                data=idle_ring.data;idle_ring.data=nullptr;idle_ring.bytes=0;reservation=std::move(idle_ring.ticket);reused=true;return;
            }}
        reservation=shared_workspace().try_acquire(bytes);
        if(!reservation)throw workspace_busy_error("aligned buffer reservation unavailable");
        data=(unsigned char*)VirtualAlloc(nullptr,bytes,MEM_RESERVE|MEM_COMMIT,PAGE_READWRITE);require(data!=nullptr,"aligned storage allocation failed");
    }
    bool ensure_pinned(staging_register_callback register_fn,staging_unregister_callback unregister_fn,stream_metrics & metrics){
        if(pin_attempted || !register_fn || !unregister_fn)return pinned;
        pin_attempted=true;metrics.staging_pin_attempted=true;const auto start=steady::now();
        if(bytes<=64*mib){try{if(register_fn(data,bytes)){pinned=true;unregister_staging=unregister_fn;reusable=false;metrics.staging_pin_succeeded=true;metrics.staging_pinned_bytes=bytes;}}catch(...){}}
        metrics.staging_pin_ms+=ms(start);metrics.staging_pin_fallback=!pinned;return pinned;
    }
    ~aligned_bytes(){
        if(pinned && unregister_staging){try{unregister_staging(data);}catch(...){std::terminate();}unregister_staging=nullptr;pinned=false;}
        if(reusable && data){std::lock_guard<std::mutex>lock(budget_mutex);
            if(!idle_ring.data && memory_allows(reserved)){
                if(idle_ring.ticket)std::terminate();
                idle_ring.data=data;idle_ring.bytes=bytes;idle_ring.ticket=std::move(reservation);data=nullptr;
            }}
        if(data)VirtualFree(data,0,MEM_RELEASE);
    }
    aligned_bytes(const aligned_bytes&)=delete;
};
struct io_job {
    unsigned char*data=nullptr;uint64_t index=0,offset=0;size_t bytes=0,submitted=0,pending=0,submitting=0;
    steady::time_point available={};
    bool active=false;void*owner=nullptr;void(*completion)(void*,bool)noexcept=nullptr;
};
class io_queue {
    HANDLE file;bool writing;size_t block,depth;
    win_handle port;workspace_ticket overhead;
    enum class request_phase {free,submitting,pending};
    struct request{OVERLAPPED ov={};io_job*job=nullptr;DWORD bytes=0;uint64_t index=0,offset=0;steady::time_point trace_start={};request_phase phase=request_phase::free;};
    std::vector<request> requests;std::vector<io_job*> jobs,completed;
    std::mutex mutex;std::condition_variable changed;std::thread worker;
    bool stopping=false,failed=false;size_t pending=0,submitting=0;
    llama_storage_abort_callback abort;void*abort_data;storage_trace_sink trace_sink;void*trace_data;uint32_t read_trace_stage;
    uint64_t transferred=0;steady::time_point first_submit={},last_complete={},first_api_start={};
    steady::time_point accounted={};uint64_t request_count=0,peak_pending=0,guard_count=0,chunks=0;
    double weighted_pending=0,holes=0,ready_holes=0,empty_time=0,guard_time=0,submit_time=0,completion_wait=0,gap_sum=0,gap_max=0;
    steady::time_point last_guard={};bool memory_ok=true;
    double submit_mutex_wait=0,submit_mutex_max=0,error_mutex_wait=0,error_mutex_max=0,relock_wait=0;
    uint64_t submit_mutex_count=0,error_mutex_count=0,sync_failures=0,completion_packets=0,job_callbacks=0,cancel_during_submit=0,post_accept_cancelled=0,peak_submitting=0;
    uint64_t sync_accepted=0,async_accepted=0;
    uint32_t priority_error=0;
    write_submit_diagnostics write_diagnostics;
    void sample_standard(write_file_standard_sample & out) noexcept {
        out.queried=true;FILE_STANDARD_INFO info={};
        if(!GetFileInformationByHandleEx(file,FileStandardInfo,&info,sizeof(info))){out.error=GetLastError();return;}
        if(info.AllocationSize.QuadPart<0 || info.EndOfFile.QuadPart<0){out.error=ERROR_INVALID_DATA;return;}
        out.allocation_bytes=uint64_t(info.AllocationSize.QuadPart);out.eof_bytes=uint64_t(info.EndOfFile.QuadPart);out.valid=true;
    }
    void sample_before_write() noexcept {
        if(!writing || write_diagnostics.before_first_write.queried)return;
        write_diagnostics.active=true;sample_standard(write_diagnostics.before_first_write);
        write_diagnostics.priorities_queried=true;
        const DWORD process=GetPriorityClass(GetCurrentProcess());
        if(process){write_diagnostics.process_priority_valid=true;write_diagnostics.process_priority_class=process;}
        else write_diagnostics.process_priority_error=GetLastError();
        const int thread=GetThreadPriority(GetCurrentThread());
        if(thread!=THREAD_PRIORITY_ERROR_RETURN){write_diagnostics.thread_priority_valid=true;write_diagnostics.thread_priority=thread;}
        else write_diagnostics.thread_priority_error=GetLastError();
    }
    void record_write(uint64_t offset,DWORD bytes,uint64_t pending_before,double wall_ms) noexcept {
        if(!writing)return;
        auto & d=write_diagnostics;const write_submit_record entry{offset,bytes,pending_before,wall_ms};
        ++d.calls;if(wall_ms>=20.0)++d.count_at_least_20ms;d.maximum_ms=std::max(d.maximum_ms,wall_ms);
        if(d.first_count<d.first.size())d.first[d.first_count++]=entry;
        if(d.top_count<d.top.size() || wall_ms>d.top[d.top_count-1].wall_ms){
            size_t at=std::min<size_t>(d.top_count,d.top.size()-1);
            while(at && wall_ms>d.top[at-1].wall_ms){d.top[at]=d.top[at-1];--at;}
            d.top[at]=entry;if(d.top_count<d.top.size())++d.top_count;
        }
    }
    void account(steady::time_point now){
        if(accounted!=steady::time_point{}){const double dt=std::chrono::duration<double,std::milli>(now-accounted).count();weighted_pending+=double(pending)*dt;
            if(pending<depth){holes+=dt;if(std::any_of(jobs.begin(),jobs.end(),[](const io_job*j){return j->submitted<j->bytes;}))ready_holes+=dt;}
            if(!pending)empty_time+=dt;
        }accounted=now;
    }
    void loop()noexcept{
        for(;;){
            const auto guard_start=steady::now();const bool query_guard=last_guard==steady::time_point{} || guard_start-last_guard>=std::chrono::milliseconds(20);
            double guard_elapsed=0;
            if(query_guard){memory_ok=memory_allows(0);guard_elapsed=ms(guard_start);last_guard=guard_start;}
            const bool cancel=aborted(abort,abort_data) || !memory_ok;
            completed.clear(); // Capacity reserved before any OS submission.
            bool completed_ok=false;
            {
                std::unique_lock<std::mutex> lock(mutex);guard_time+=guard_elapsed;if(query_guard)++guard_count;if(cancel){stopping=true;failed=true;}
                if(stopping && pending)CancelIoEx(file,nullptr);
                if(!stopping){
                    for(auto&r:requests)if(r.phase==request_phase::free){
                        io_job*j=nullptr;
                        {const auto found=std::find_if(jobs.begin(),jobs.end(),[](io_job*value){return value->submitted<value->bytes;});if(found==jobs.end())break;j=*found;}
                        r.ov={};const uint64_t offset=j->offset+j->submitted;r.ov.Offset=DWORD(offset);r.ov.OffsetHigh=DWORD(offset>>32);
                        r.bytes=DWORD(std::min(block,j->bytes-j->submitted));r.job=j;r.index=j->index;r.offset=offset;r.trace_start={};r.phase=request_phase::submitting;
                        auto*const data=j->data+j->submitted;++j->submitting;++submitting;peak_submitting=std::max<uint64_t>(peak_submitting,submitting);
                        // Once-only queries happen BEFORE the existing API timer.
                        // No per-call system query, buffer touch or queue-policy change.
                        sample_before_write();const uint64_t pending_before=pending;
                        const auto submit_start=steady::now();if(trace_sink && !writing)r.trace_start=submit_start;if(first_api_start==steady::time_point{})first_api_start=submit_start;
                        // Requests/jobs/backing storage have fixed lifetimes. The worker
                        // is the sole submitter AND completion consumer: an immediate
                        // completion queues until accepted accounting below is complete.
                        lock.unlock();DWORD immediate=0;const BOOL ok=writing?WriteFile(file,data,r.bytes,&immediate,&r.ov):ReadFile(file,data,r.bytes,&immediate,&r.ov);const DWORD submit_error=ok?ERROR_SUCCESS:GetLastError();const auto api_end=steady::now();
#ifdef LLAMA_STORAGE_TESTING
                        if((ok || submit_error==ERROR_IO_PENDING) && test_stop_after_accept.load(std::memory_order_acquire) && test_stop_after_accept.exchange(false)){
                            std::lock_guard<std::mutex> stop_lock(mutex);stopping=true;
                        }
#endif
                        const bool abort_after=aborted(abort,abort_data);const auto relock_start=steady::now();lock.lock();relock_wait+=ms(relock_start);
                        const double api_ms=std::chrono::duration<double,std::milli>(api_end-submit_start).count();submit_time+=api_ms;record_write(offset,r.bytes,pending_before,api_ms);
                        --j->submitting;--submitting;const bool stop_after=stopping || abort_after;
                        if(stop_after){++cancel_during_submit;failed=true;stopping=true;}
                        if(!ok && submit_error!=ERROR_IO_PENDING){++sync_failures;r.job=nullptr;r.phase=request_phase::free;failed=true;stopping=true;break;}
                        r.phase=request_phase::pending;
                        if(ok)++sync_accepted;else ++async_accepted;
                        const auto submitted_at=steady::now();if(first_submit==steady::time_point{}){first_submit=submitted_at;accounted=submitted_at;}
                        account(submitted_at);if(!j->submitted){const double gap=std::chrono::duration<double,std::milli>(submitted_at-j->available).count();gap_sum+=gap;gap_max=std::max(gap_max,gap);++chunks;}
                        j->submitted+=r.bytes;++j->pending;++pending;
                        ++request_count;peak_pending=std::max<uint64_t>(peak_pending,pending);
                        // A stop can arrive after the preceding CancelIoEx but before
                        // this API accepted its request. Cancel THIS accepted request;
                        // ERROR_NOT_FOUND still requires its queued completion to drain.
                        if(stop_after){++post_accept_cancelled;CancelIoEx(file,&r.ov);break;}
                    }
                }
                for(auto it=jobs.begin();it!=jobs.end();){auto*j=*it;
                    if(!j->pending && !j->submitting && (stopping || j->submitted==j->bytes)){j->active=false;completed.push_back(j);++job_callbacks;it=jobs.erase(it);}else ++it;
                }
                completed_ok=!failed && !stopping;
                if(jobs.empty() && !pending && !submitting){changed.notify_all();if(stopping){lock.unlock();for(auto*j:completed)j->completion(j->owner,false);break;}}
                if(!pending && !submitting && completed.empty()){changed.wait_for(lock,std::chrono::milliseconds(10));continue;}
            }
            for(auto*j:completed)j->completion(j->owner,completed_ok);
            {std::lock_guard<std::mutex>lock(mutex);if(!pending)continue;}
            DWORD bytes=0;ULONG_PTR key=0;OVERLAPPED*done=nullptr;
            const auto wait_start=steady::now();const BOOL ok=GetQueuedCompletionStatus(port.value,&bytes,&key,&done,20);const DWORD completion_error=ok?ERROR_SUCCESS:GetLastError();const double waited=ms(wait_start);
            if(!done){std::lock_guard<std::mutex>lock(mutex);completion_wait+=waited;if(!ok && completion_error!=WAIT_TIMEOUT){failed=true;stopping=true;}continue;}
            uint64_t event_index=0,event_offset=0,event_bytes=0;steady::time_point event_start={},event_end={};bool trace_event=false;
            {std::lock_guard<std::mutex> lock(mutex);completion_wait+=waited;auto found=std::find_if(requests.begin(),requests.end(),[&](const request&r){return &r.ov==done;});
                if(found==requests.end() || !found->job || found->phase!=request_phase::pending || key!=1){failed=true;stopping=true;continue;}
                account(steady::now());auto*j=found->job;--j->pending;--pending;transferred+=bytes;++completion_packets;
                last_complete=steady::now();
                if(trace_sink && !writing && found->trace_start!=steady::time_point{}){event_index=found->index;event_offset=found->offset;event_bytes=bytes;event_start=found->trace_start;event_end=last_complete;trace_event=true;}
                if(!ok || bytes!=found->bytes){failed=true;stopping=true;}found->job=nullptr;found->phase=request_phase::free;
            }
            if(trace_event)trace_sink(trace_data,read_trace_stage,event_index,event_offset,event_bytes,monotonic_ns(event_start),monotonic_ns(event_end));
        }
        changed.notify_all();
    }
public:
    io_queue(HANDLE h,bool write,size_t io_block,size_t qd,size_t slots,const stream_options&o,uint32_t read_stage=storage_trace_read):file(h),writing(write),block(io_block),depth(qd),
        // Charge both fixed queue diagnostics and their result-metrics copy.
        // exact_io associates the metadata caller with this same port. It
        // may remain runnable during export/parse; allow that caller AND the
        // sole completion worker, without adding threads or changing I/O QD.
        port(CreateIoCompletionPort(h,nullptr,1,2)),overhead(shared_workspace().try_acquire(mib+65536+slots*sizeof(io_job*)+qd*sizeof(request)+2*sizeof(write_submit_diagnostics))),
        abort(o.abort),abort_data(o.abort_data),trace_sink(o.trace_sink),trace_data(o.trace_data),read_trace_stage(read_stage){
        priority_error=normal_io_priority(h);
        require(port.value && port.value!=INVALID_HANDLE_VALUE,"storage IOCP unavailable");
        if(!overhead)throw workspace_busy_error("I/O queue reservation unavailable");
        requests.resize(qd);jobs.reserve(slots);completed.reserve(slots);
    }
    ~io_queue(){cancel_and_drain();}
    void start(){require(!worker.joinable(),"storage I/O worker already started");worker=std::thread([this]{loop();});}
    HANDLE completion_port()const noexcept{return port.value;}
    steady::time_point last_completion(){std::lock_guard<std::mutex>lock(mutex);return last_complete;}
    void submit(io_job&job){const auto wait=steady::now();std::lock_guard<std::mutex>lock(mutex);const double waited=ms(wait);submit_mutex_wait+=waited;submit_mutex_max=std::max(submit_mutex_max,waited);++submit_mutex_count;require(!stopping && !failed && !job.active && jobs.size()<jobs.capacity(),"storage I/O queue closed or full");if(first_submit!=steady::time_point{})account(steady::now());if(job.available==steady::time_point{})job.available=steady::now();job.submitted=job.pending=job.submitting=0;job.active=true;jobs.push_back(&job);changed.notify_all();}
    void drain(){std::unique_lock<std::mutex>lock(mutex);changed.wait(lock,[&]{return jobs.empty() && !pending && !submitting;});require(!failed,"storage asynchronous I/O failed or cancelled");
        // Payload completion only: frame table/footer are written AFTER this.
        if(writing && !write_diagnostics.after_payload_drain.queried)sample_standard(write_diagnostics.after_payload_drain);}
    bool error(){const auto wait=steady::now();std::lock_guard<std::mutex>lock(mutex);const double waited=ms(wait);error_mutex_wait+=waited;error_mutex_max=std::max(error_mutex_max,waited);++error_mutex_count;return failed;}
    void cancel_and_drain()noexcept{{std::lock_guard<std::mutex>lock(mutex);stopping=true;changed.notify_all();}if(worker.joinable())worker.join();}
    uint64_t bytes(){std::lock_guard<std::mutex>lock(mutex);return transferred;}
    double duration_ms(){std::lock_guard<std::mutex>lock(mutex);return first_submit==steady::time_point{}?0:std::chrono::duration<double,std::milli>(last_complete-first_submit).count();}
    void trace(stream_metrics&out){std::lock_guard<std::mutex>lock(mutex);const double span=first_submit==steady::time_point{}?0:std::chrono::duration<double,std::milli>(last_complete-first_submit).count();
        out.normal_io_priority_set_succeeded=priority_error==0;out.normal_io_priority_error=priority_error;
        out.io_requests=request_count;out.io_peak_outstanding=peak_pending;out.io_mean_outstanding=span>0?weighted_pending/span:0;out.io_qd_holes_ms=holes;out.io_ready_holes_ms=ready_holes;out.io_empty_ms=empty_time;
        out.guard_checks=guard_count;out.guard_query_ms=guard_time;out.io_submit_api_ms=submit_time;out.io_completion_wait_ms=completion_wait;out.chunk_to_submit_mean_ms=chunks?gap_sum/chunks:0;out.chunk_to_submit_max_ms=gap_max;
        out.io_submit_mutex_wait_ms=submit_mutex_wait;out.io_submit_mutex_wait_max_ms=submit_mutex_max;out.io_submit_mutex_acquisitions=submit_mutex_count;out.io_error_mutex_wait_ms=error_mutex_wait;out.io_error_mutex_wait_max_ms=error_mutex_max;out.io_error_mutex_acquisitions=error_mutex_count;out.io_relock_wait_ms=relock_wait;
        out.io_sync_failed_requests=sync_failures;out.io_completion_packets=completion_packets;out.io_job_callbacks=job_callbacks;out.io_cancel_during_submit=cancel_during_submit;out.io_post_accept_cancelled=post_accept_cancelled;out.io_peak_submitting=peak_submitting;
        out.io_pending_requests=pending;out.io_submitting_requests=submitting;out.io_sync_accepted_requests=sync_accepted;out.io_async_accepted_requests=async_accepted;
        out.write_submit=write_diagnostics;
        out.io_submission_start_span_ms=first_api_start!=steady::time_point{} && last_complete!=steady::time_point{}?std::chrono::duration<double,std::milli>(last_complete-first_api_start).count():0;}
};

// Small aligned metadata transfers occur before/after the asynchronous worker,
// never concurrently on its completion port.
void exact_io(HANDLE file,HANDLE port,void*data,size_t bytes,uint64_t offset,bool write,const stream_options&options,double*guard_duration=nullptr){
    OVERLAPPED ov={};ov.Offset=DWORD(offset);ov.OffsetHigh=DWORD(offset>>32);DWORD immediate=0;
    const BOOL ok=write?WriteFile(file,data,DWORD(bytes),&immediate,&ov):ReadFile(file,data,DWORD(bytes),&immediate,&ov);
    require(ok || GetLastError()==ERROR_IO_PENDING,"storage metadata submission failed");
    DWORD completed=0;ULONG_PTR key=0;OVERLAPPED*done=nullptr;BOOL result=FALSE;bool cancelled=false;
    for(;;){
        if(!cancelled){
            const auto guard_start=guard_duration?steady::now():steady::time_point{};
            const bool stop=aborted(options.abort,options.abort_data) || !memory_allows(0);
            if(guard_duration)*guard_duration+=ms(guard_start);
            if(stop){cancelled=true;CancelIoEx(file,&ov);}
        }
        result=GetQueuedCompletionStatus(port,&completed,&key,&done,20);
        if(done==&ov)break;
        if(done || (!result && GetLastError()!=WAIT_TIMEOUT)){CancelIoEx(file,&ov);DWORD ignored=0;GetOverlappedResult(file,&ov,&ignored,TRUE);throw std::runtime_error("storage metadata completion failed after drain");}
    }
    require(!cancelled && key==1 && result && completed==bytes,"storage metadata transfer failed or cancelled");
}
// Bootstrap only: the file is buffered/overlapped and NOT associated with an
// IOCP yet. A private event owns completion; cancellation drains before return.
void bootstrap_read(HANDLE file,void*data,size_t bytes,uint64_t offset,const stream_options&options){
    require(bytes && bytes<=65536 && !aborted(options.abort,options.abort_data) && memory_allows(0),"storage discovery cancelled or unavailable");
    (void)normal_io_priority(file);
    win_handle event(CreateEventW(nullptr,TRUE,FALSE,nullptr));
    require(event.value && event.value!=INVALID_HANDLE_VALUE,"storage discovery event unavailable");
    OVERLAPPED ov={};ov.Offset=DWORD(offset);ov.OffsetHigh=DWORD(offset>>32);ov.hEvent=event.value;
    DWORD immediate=0;const BOOL submitted=ReadFile(file,data,DWORD(bytes),&immediate,&ov);
    require(submitted || GetLastError()==ERROR_IO_PENDING,"storage discovery submission failed");
    DWORD completed=0;bool cancelled=false;
    try {
        for(;;){
            if(GetOverlappedResult(file,&ov,&completed,FALSE))break;
            require(GetLastError()==ERROR_IO_INCOMPLETE,"storage discovery completion failed");
            if(!cancelled && (aborted(options.abort,options.abort_data) || !memory_allows(0))){cancelled=true;CancelIoEx(file,&ov);}
            const DWORD waited=WaitForSingleObject(event.value,20);
            require(waited==WAIT_OBJECT_0 || waited==WAIT_TIMEOUT,"storage discovery event wait failed");
        }
    } catch (...) {CancelIoEx(file,&ov);DWORD drained=0;GetOverlappedResult(file,&ov,&drained,TRUE);throw;}
    require(!cancelled && completed==bytes && !aborted(options.abort,options.abort_data),"storage discovery short or cancelled");
}
// Before IOCP association only. Ordinary control failures are advisory; an
// accepted request is always completed/drained before its event/input die.
DWORD set_sparse_guarded(HANDLE file,const stream_options&options){
    require(!aborted(options.abort,options.abort_data) && memory_allows(0),"storage sparse control cancelled or unavailable");
    win_handle event(CreateEventW(nullptr,TRUE,FALSE,nullptr));
    if(!event.value || event.value==INVALID_HANDLE_VALUE)return GetLastError();
    FILE_SET_SPARSE_BUFFER input={TRUE};OVERLAPPED ov={};ov.hEvent=event.value;
    DWORD bytes=0;const BOOL submitted=DeviceIoControl(file,FSCTL_SET_SPARSE,&input,sizeof(input),nullptr,0,&bytes,&ov);
    const DWORD initial=submitted?ERROR_SUCCESS:GetLastError();
    if(!submitted && initial!=ERROR_IO_PENDING)return initial;
    bool cancelled=false;DWORD error=ERROR_SUCCESS;
    try {
        for(;;){
            const BOOL done=GetOverlappedResult(file,&ov,&bytes,FALSE);
            error=done?ERROR_SUCCESS:GetLastError();
            if(done || error!=ERROR_IO_INCOMPLETE)break;
            if(!cancelled && (aborted(options.abort,options.abort_data) || !memory_allows(0))){cancelled=true;CancelIoEx(file,&ov);}
            const DWORD waited=WaitForSingleObject(event.value,20);
            require(waited==WAIT_OBJECT_0 || waited==WAIT_TIMEOUT,"storage sparse control wait failed");
        }
    } catch (...) {CancelIoEx(file,&ov);DWORD drained=0;GetOverlappedResult(file,&ov,&drained,TRUE);throw;}
    require(!cancelled && !aborted(options.abort,options.abort_data) && memory_allows(0),"storage sparse control cancelled or unavailable");
    return error;
}
uint64_t frame_size(uint64_t logical,uint64_t chunk,uint64_t alignment){
    require(chunk>=integrity::minimum_chunk_bytes && chunk<=integrity::maximum_chunk_bytes && !(chunk&(chunk-1)) &&
            alignment>=512 && alignment<=65536 && !(alignment&(alignment-1)) && chunk%alignment==0 && logical<=maximum_file_bytes,"invalid storage frame geometry");
    const uint64_t leaves=logical/chunk+(logical%chunk!=0),data_end=rounded(logical,alignment),table=rounded(leaves*32,alignment);
    require(data_end<=maximum_file_bytes-table && data_end+table<=maximum_file_bytes-alignment,
            "storage framed generation exceeds the representable file length");return data_end+table+alignment;
}
llama_storage_profile selected_profile(const stream_options&o){
    require(!o.cache_root.empty(),"storage cache root is required");llama_storage_profile profile={};
    llama_storage_profile_get(o.cache_root.c_str(),false,o.abort,o.abort_data,&profile);
    require(profile.status!=LLAMA_STORAGE_CANCELLED && profile.volume_id[0] && profile.alignment_bytes>=512 && profile.alignment_bytes<=65536,"storage volume profile unavailable");
    return profile;
}
}

uint64_t stream_physical_size_bound(uint64_t logical,const stream_options&o){const auto p=selected_profile(o);return frame_size(logical,o.integrity_chunk_bytes,p.alignment_bytes);}

struct stream_writer::impl {
    stream_options options;stream_result result;steady::time_point begin=steady::now();
    directory_pin root,parent;std::wstring current_path;
    win_handle file;std::unique_ptr<io_queue> io;
    workspace_ticket metadata;std::unique_ptr<aligned_bytes> pool;
    std::vector<digest32> table;
    struct slot {impl*owner=nullptr;uint64_t index=0;size_t logical=0;bool busy=false,hash_done=false,io_done=false;steady::time_point hash_submitted={};io_job job;};
    std::vector<slot> slots;std::unique_ptr<integrity::builder> hasher;
    std::mutex mutex;std::condition_variable changed;std::atomic<bool> failed{false};bool finished=false,published=false,borrowed=false,failure_recorded=false;
    size_t stride=0,count=0,filled=0;uint64_t next_index=0,total=0,max_logical=0;
    uint64_t hash_completed=0,hash_progress=0;double hash_completion_sum=0,hash_completion_max=0;
    static void io_complete(void*arg,bool ok)noexcept{auto&s=*static_cast<slot*>(arg);auto&self=*s.owner;{std::lock_guard<std::mutex>lock(self.mutex);s.io_done=true;if(!ok)self.failed=true;}self.changed.notify_all();}
    static void hash_complete(void*arg,integrity::status status,uint64_t index,const digest32*digest)noexcept{
        auto&self=*static_cast<impl*>(arg);{std::lock_guard<std::mutex>lock(self.mutex);auto&s=self.slots[size_t(index%self.count)];
            if(status!=integrity::status::ok || !digest || !s.busy || s.index!=index || index>=self.table.size())self.failed=true;
            else self.table[size_t(index)]=*digest;s.hash_done=true;
            const double latency=ms(s.hash_submitted);self.hash_completion_sum+=latency;self.hash_completion_max=std::max(self.hash_completion_max,latency);++self.hash_completed;++self.hash_progress;}self.changed.notify_all();
    }
    impl(const std::string&path,const stream_options&o):options(o),root(fs::u8path(o.cache_root)),parent(fs::u8path(path).parent_path()){
        result.metrics.setup_path_pin_ms=ms(begin);
        require(same_prefix(parent.name,root.name),"storage target is outside its pinned cache root");
        require(options.maximum_logical_bytes<=maximum_file_bytes && (options.logical_bytes==unknown_logical_bytes || options.logical_bytes<=options.maximum_logical_bytes),"invalid storage logical length");
        auto stage=steady::now();result.metrics.profile=selected_profile(options);result.metrics.setup_profile_lookup_ms=ms(stage);result.alignment_bytes=result.metrics.profile.alignment_bytes;result.chunk_bytes=options.integrity_chunk_bytes;
        const auto minimum_physical=frame_size(0,result.chunk_bytes,result.alignment_bytes);
        const auto available=fs::space(fs::path(parent.name)).available;
        require(options.reserve_disk_bytes<=available && minimum_physical<=available-options.reserve_disk_bytes,
                "storage generation would cross disk reserve");
        const auto writable=available-options.reserve_disk_bytes;
        max_logical=options.logical_bytes;
        if(max_logical==unknown_logical_bytes){
            // Unknown-size streams reserve tables against a physical bound,
            // rather than allocating metadata for the entire address space.
            uint64_t lo=0,hi=std::min<uint64_t>(options.maximum_logical_bytes,writable);
            while(lo<hi){
                const uint64_t mid=lo+(hi-lo+1)/2;
                bool fits=false;
                try{fits=frame_size(mid,result.chunk_bytes,result.alignment_bytes)<=writable;}
                catch(const std::runtime_error &){/* Geometry is valid; the frame would exceed its offset range. */}
                if(fits)lo=mid;else hi=mid-1;
            }
            max_logical=lo;
        }
        const auto maximum_physical=frame_size(max_logical,result.chunk_bytes,result.alignment_bytes);
        require(maximum_physical<=writable,"storage generation would cross disk reserve");
        const uint64_t max_leaves=max_logical/result.chunk_bytes+(max_logical%result.chunk_bytes!=0);
        stride=size_t(rounded(std::max<uint64_t>(1,std::min<uint64_t>(result.chunk_bytes,max_logical)),result.alignment_bytes));
        // Keep the 8 MiB default's 48 MiB ring allowance when diagnosing
        // smaller integrity leaves. The hash builder accepts at most 64 jobs.
        count=size_t(std::max<uint64_t>(1,std::min<uint64_t>(max_leaves,
            std::min<uint64_t>(64,std::max<uint64_t>(1,48*mib/stride)))));
        require(stride<=workspace_limit_bytes/count,"storage ring exceeds workspace");
        stage=steady::now();metadata=shared_workspace().try_acquire(max_leaves*32+count*(sizeof(slot)+256)+65536);require(bool(metadata),"storage writer metadata budget exhausted");
        table.resize(size_t(max_leaves));slots.resize(count);pool=std::make_unique<aligned_bytes>(stride*count,options.reuse_ring_buffers);
        result.metrics.ring_buffer_reuse_count=pool->reused?1:0;
        result.metrics.setup_pool_metadata_ms=ms(stage);
        for(size_t i=0;i<count;++i){slots[i].owner=this;slots[i].job.owner=&slots[i];slots[i].job.completion=io_complete;}
        current_path=parent.name+leaf_name(fs::u8path(path));
        const auto&t=result.metrics.profile.write;
        stage=steady::now();file.value=CreateFileW(current_path.c_str(),GENERIC_WRITE|DELETE|FILE_READ_ATTRIBUTES,0,nullptr,CREATE_NEW,FILE_FLAG_OVERLAPPED|FILE_FLAG_SEQUENTIAL_SCAN|FILE_FLAG_OPEN_REPARSE_POINT|
                    (t.mode==LLAMA_STORAGE_UNBUFFERED?FILE_FLAG_NO_BUFFERING:0),nullptr);
        require(file.value!=INVALID_HANDLE_VALUE,"storage owned generation create failed");
        try{
            validate_file(file.value,parent.name);
            result.metrics.setup_open_validate_ms=ms(stage);
            if(options.sparse_presize && options.logical_bytes!=unknown_logical_bytes){
                result.metrics.sparse_presize_attempted=true;
                const auto started=steady::now();
                const DWORD error=set_sparse_guarded(file.value,options);
                result.metrics.sparse_presize_ms=ms(started);
                result.metrics.sparse_presize_succeeded=error==ERROR_SUCCESS;
                result.metrics.sparse_presize_error=error;
                FILE_ATTRIBUTE_TAG_INFO attributes={};
                result.metrics.sparse_presize_attributes_valid=GetFileInformationByHandleEx(file.value,FileAttributeTagInfo,&attributes,sizeof(attributes))!=FALSE;
                if(result.metrics.sparse_presize_attributes_valid)result.metrics.sparse_presize_file_attributes=attributes.FileAttributes;
            }
            if((options.presize_file || options.sparse_presize) && options.logical_bytes!=unknown_logical_bytes){
                // This is the exclusively owned unpublished generation. EOF
                // reservation does NOT mark unwritten bytes valid; every byte
                // must still complete its ordinary write/hash before publish.
                FILE_END_OF_FILE_INFO length={};
                length.EndOfFile.QuadPart=LONGLONG(frame_size(options.logical_bytes,result.chunk_bytes,result.alignment_bytes));
                result.metrics.presize_file_attempted=true;
                result.metrics.presize_file_bytes=uint64_t(length.EndOfFile.QuadPart);
                const auto started=steady::now();
                const BOOL sized=SetFileInformationByHandle(file.value,FileEndOfFileInfo,&length,sizeof(length));
                const DWORD error=sized?ERROR_SUCCESS:GetLastError();
                result.metrics.presize_file_ms=ms(started);
                result.metrics.presize_file_succeeded=sized!=FALSE;
                result.metrics.presize_file_error=error;
            }
            if(options.reserve_extents && options.logical_bytes!=unknown_logical_bytes){
                // Exact known frame only: reserve allocation without changing
                // valid-data length, privileges, framing or payload contents.
                FILE_ALLOCATION_INFO allocation={};
                allocation.AllocationSize.QuadPart=LONGLONG(frame_size(options.logical_bytes,result.chunk_bytes,result.alignment_bytes));
                result.metrics.reserve_extents_attempted=true;
                result.metrics.reserve_extents_bytes=uint64_t(allocation.AllocationSize.QuadPart);
                const auto allocation_start=steady::now();
                const BOOL allocated=SetFileInformationByHandle(file.value,FileAllocationInfo,&allocation,sizeof(allocation));
                const DWORD allocation_error=allocated?ERROR_SUCCESS:GetLastError();
                result.metrics.reserve_extents_ms=ms(allocation_start);
                result.metrics.reserve_extents_succeeded=allocated!=FALSE;
                result.metrics.reserve_extents_error=allocation_error;
                // Unsupported/failed preallocation leaves ordinary writes
                // enabled; final hash, flush and publication remain mandatory.
            }
            const size_t block=std::max<size_t>(result.alignment_bytes,std::min<uint64_t>(t.block_bytes,result.chunk_bytes));
            const size_t qd=std::max<uint32_t>(1,t.queue_depth);
            result.metrics.io_mode=t.mode;result.metrics.io_block_bytes=uint32_t(block);result.metrics.io_queue_depth=uint32_t(qd);
            stage=steady::now();io=std::make_unique<io_queue>(file.value,true,block,qd,count,options);result.metrics.setup_queue_create_ms=ms(stage);
            integrity::specification spec;spec.chunk_bytes=result.chunk_bytes;spec.logical_bytes=options.logical_bytes;
            integrity::options hash_options;hash_options.workers=unsigned(std::min<size_t>(count,options.hash_workers?options.hash_workers:std::min<unsigned>(4,std::max<unsigned>(1,std::thread::hardware_concurrency()))));
            hash_options.queue_limit=unsigned(count);hash_options.abort=options.abort;hash_options.abort_data=options.abort_data;
            stage=steady::now();integrity::status status;hasher=integrity::builder::create(spec,shared_workspace(),hash_options,status);require(bool(hasher),"storage parallel hash resources unavailable");
            io->start();result.metrics.setup_worker_start_ms=ms(stage);result.metrics.setup_ms=ms(begin);
        }catch(...){if(io)io->cancel_and_drain();dispose(file.value);throw;}
    }
    ~impl(){cancel();}
    void check(){require(!failed && !aborted(options.abort,options.abort_data) && !io->error(),"storage writer cancelled or failed");}
    bool pin_staging(staging_register_callback r,staging_unregister_callback u){return pool->ensure_pinned(r,u,result.metrics);}
    mutable_buffer acquire(){
        require(!finished && !borrowed,"storage writer already finished or borrowed");require(total<max_logical,"storage logical bound reached");
        auto&s=slots[size_t(next_index%count)];
        std::unique_lock<std::mutex>lock(mutex);
        while(!filled && s.busy && !(s.hash_done && s.io_done)){check();const bool pending_hash=!s.hash_done,pending_io=!s.io_done;const auto wait=steady::now();changed.wait_for(lock,std::chrono::milliseconds(10));const double waited=ms(wait);result.metrics.producer_wait_ms+=waited;
            if(pending_hash && pending_io)result.metrics.producer_wait_both_ms+=waited;else if(pending_hash)result.metrics.producer_wait_hash_ms+=waited;else result.metrics.producer_wait_io_ms+=waited;}
        check();if(!filled){s.busy=true;s.hash_done=s.io_done=false;s.index=next_index;}
        borrowed=true;return {pool->data+size_t(next_index%count)*stride+filled,size_t(std::min<uint64_t>(stride-filled,max_logical-total))};
    }
    void queue_leaf(){
        auto&s=slots[size_t(next_index%count)];s.logical=filled;
        s.job.available=steady::now();
        const size_t padded=size_t(rounded(filled,result.alignment_bytes));auto*data=pool->data+size_t(next_index%count)*stride;
        if(padded>filled)std::memset(data+filled,0,padded-filled);
        integrity::borrowed_chunk chunk{data,filled,next_index,next_index*result.chunk_bytes,&pool->reservation};
        for(;;){uint64_t progress;{std::lock_guard<std::mutex>lock(mutex);progress=hash_progress;s.hash_submitted=steady::now();}
            const auto status=hasher->try_submit(chunk,hash_complete,this);if(status==integrity::status::ok)break;
            require(status==integrity::status::backpressure,"storage leaf hash submission failed");std::unique_lock<std::mutex>lock(mutex);check();++result.metrics.hash_backpressure_events;if(hash_progress!=progress)++result.metrics.hash_notifications_before_wait;
            const auto wait=steady::now();changed.wait_for(lock,std::chrono::milliseconds(1));result.metrics.hash_backpressure_wait_ms+=ms(wait);}
        s.job.data=data;s.job.offset=next_index*result.chunk_bytes;s.job.bytes=padded;io->submit(s.job);
        ++next_index;filled=0;
    }
    void commit(size_t n){require(borrowed && n<=stride-filled && n<=max_logical-total,"invalid storage borrowed buffer commit");borrowed=false;
        if(!n && !filled){std::lock_guard<std::mutex>lock(mutex);slots[size_t(next_index%count)].busy=false;changed.notify_all();return;}
        filled+=n;total+=n;if(filled==result.chunk_bytes || total==max_logical)queue_leaf();}
    void cancel()noexcept{
        failed=true;
        if(io)io->cancel_and_drain();if(hasher)hasher->cancel_and_drain();
        if(!finished && !failure_recorded && file.value!=INVALID_HANDLE_VALUE){failure_recorded=true;try{auto metrics=result.metrics;metrics.logical_bytes=total;metrics.written_bytes=io?io->bytes():0;metrics.total_ms=ms(begin);if(io)io->trace(metrics);if(hasher)metrics.hash_leaf_work_wall_sum_ms=double(hasher->leaf_work_wall_ns())/1e6;record_stream_transfer(metrics,LLAMA_STORAGE_WRITE,false,stream_transfer_stage::failed_or_cancelled,"payload cancelled or unfinished; no manifest publication");}catch(...){}}
        if(!published && file.value!=INVALID_HANDLE_VALUE)dispose(file.value);file.close();changed.notify_all();
    }
    stream_result finish(){
        require(!finished && !borrowed,"storage writer finish state invalid");check();if(filled)queue_leaf();
        require(options.logical_bytes==unknown_logical_bytes || total==options.logical_bytes,"storage serialized size differs from its exact plan");
        const auto hash_start=steady::now();const auto hashed=hasher->finish(total);result.metrics.hash_wait_ms=ms(hash_start);
        require(hashed.code==integrity::status::ok,"storage final Merkle reduction failed");
        result.metrics.hash_leaf_work_wall_sum_ms=double(hasher->leaf_work_wall_ns())/1e6;
        // finish() joined every hash worker and completed every callback.
        // Release their CNG resources while the trailing writes can still run.
        hasher.reset();
        io->drain();
        {std::lock_guard<std::mutex>lock(mutex);require(!failed,"storage write/hash completion failed");}
        result.root=hashed.root;result.logical_bytes=total;result.leaf_count=hashed.leaf_count;result.physical_bytes=frame_size(total,result.chunk_bytes,result.alignment_bytes);
        const uint64_t table_offset=rounded(total,result.alignment_bytes),table_bytes=result.leaf_count*32,table_padded=rounded(table_bytes,result.alignment_bytes);
        const size_t meta_bytes=size_t(table_padded+result.alignment_bytes);
        aligned_bytes auxiliary(meta_bytes);
        if(table_bytes)std::memcpy(auxiliary.data,table.data(),size_t(table_bytes));
        if(table_padded>table_bytes)std::memset(auxiliary.data+size_t(table_bytes),0,size_t(table_padded-table_bytes));
        auto*f=auxiliary.data+size_t(table_padded);
        std::memset(f,0,size_t(result.alignment_bytes));
        put64(f,frame_magic);put64(f+8,1);put64(f+16,total);put64(f+24,result.chunk_bytes);put64(f+32,result.leaf_count);put64(f+40,table_offset);put64(f+48,table_bytes);put64(f+56,result.physical_bytes);std::memcpy(f+64,result.root.data(),32);
        table_write(auxiliary.data,meta_bytes,table_offset);
        const auto flush=steady::now();require(FlushFileBuffers(file.value)!=FALSE,"storage final durable flush failed");result.metrics.flush_ms=ms(flush);check();
        io->cancel_and_drain();
        result.metrics.logical_bytes=total;result.metrics.physical_bytes=result.physical_bytes;result.metrics.written_bytes=io->bytes()+meta_bytes;
        result.metrics.write_io_ms=io->duration_ms();
        io->trace(result.metrics);result.metrics.metadata_write_count=1;result.metrics.metadata_table_write_bytes=table_padded;result.metrics.metadata_footer_write_bytes=result.alignment_bytes;
        result.metrics.hash_completion_mean_ms=hash_completed?hash_completion_sum/hash_completed:0;result.metrics.hash_completion_max_ms=hash_completion_max;
        result.metrics.total_ms=ms(begin);result.metrics.workspace_peak_bytes=shared_workspace().snapshot().peak_reserved_bytes;
        finished=true;
        record_stream_transfer(result.metrics,LLAMA_STORAGE_WRITE,true,stream_transfer_stage::payload_finished,"durable payload finished; manifest publication belongs to caller");
        std::fprintf(stderr,"llama_storage_stream: save logical=%llu physical=%llu mode=%u block=%u qd=%u elapsed_ms=%.3f flush_ms=%.3f MBps=%.3f\n",(unsigned long long)total,(unsigned long long)result.physical_bytes,result.metrics.profile.write.mode,result.metrics.profile.write.block_bytes,result.metrics.profile.write.queue_depth,result.metrics.total_ms,result.metrics.flush_ms,double(result.physical_bytes)/1000/result.metrics.total_ms);
        return result;
    }
    void table_write(void*data,size_t size,uint64_t offset){exact_io(file.value,io->completion_port(),data,size,offset,true,options);}
    void publish(const std::string &path){require(finished && !published && !failed && !aborted(options.abort,options.abort_data),"storage generation not ready for publication");directory_pin destination(fs::u8path(path).parent_path());require(CompareStringOrdinal(destination.name.c_str(),-1,parent.name.c_str(),-1,TRUE)==CSTR_EQUAL,"storage publication must stay in its pinned directory");rename_owned(file.value,parent.name+leaf_name(fs::u8path(path)));published=true;file.close();}
};

stream_writer::stream_writer(std::unique_ptr<impl>p):state(std::move(p)){}
std::unique_ptr<stream_writer> stream_writer::create(const std::string&path,const stream_options&o){return std::unique_ptr<stream_writer>(new stream_writer(std::make_unique<impl>(path,o)));}
stream_writer::~stream_writer()=default;
mutable_buffer stream_writer::acquire_buffer(){return state->acquire();}
void stream_writer::commit_buffer(size_t bytes){state->commit(bytes);}
bool stream_writer::pin_staging(staging_register_callback r,staging_unregister_callback u){return state->pin_staging(r,u);}
void stream_writer::append(const void*source,size_t size){require(source || !size,"null storage source");const auto*data=(const unsigned char*)source;while(size){auto out=acquire_buffer();const auto n=std::min(size,out.capacity);std::memcpy(out.data,data,n);commit_buffer(n);data+=n;size-=n;}}
stream_result stream_writer::finish(){return state->finish();}
void stream_writer::publish_as(const std::string&path){state->publish(path);}
void stream_writer::cancel_and_drain()noexcept{state->cancel();}

struct stream_reader::impl {
    stream_options options;stream_result expected;stream_metrics measured;steady::time_point begin=steady::now();
    stream_provenance source_provenance=stream_provenance::expected_root;
    directory_pin root,parent;win_handle file;std::unique_ptr<io_queue>io;
    workspace_ticket metadata,worker_memory;std::unique_ptr<aligned_bytes>pool;
    std::vector<digest32>table;std::vector<unsigned char>verified;bool verification_recorded=false;
    struct slot{impl*owner=nullptr;uint64_t index=0;size_t logical=0,users=0;bool busy=false,io_done=false,hashing=false,ready=false;steady::time_point hash_available={};io_job job;};
    std::vector<slot>slots;std::vector<std::unique_ptr<integrity::leaf_hasher>> leaf_hashers;std::vector<std::thread>workers;
    std::mutex mutex;std::condition_variable changed;std::atomic<bool>failed{false},closing{false};
    size_t count=0,stride=0;double hash_latency=0,hash_max=0,consumer_ms=0,hash_work=0;uint64_t hash_completions=0,authenticated_leaves=0;steady::time_point last_authentication={};
    static bool stopped(void*arg)noexcept{auto&self=*static_cast<impl*>(arg);return self.closing || aborted(self.options.abort,self.options.abort_data);}
    static void io_complete(void*arg,bool ok)noexcept{auto&s=*static_cast<slot*>(arg);auto&self=*s.owner;
        {std::lock_guard<std::mutex>lock(self.mutex);s.io_done=true;s.hash_available=steady::now();if(!ok)self.failed=true;else if(self.verified[size_t(s.index)])self.measured.read_reread_bytes+=s.job.bytes;else self.measured.read_unique_bytes+=s.job.bytes;}self.changed.notify_all();}
    static bool table_digest(void*arg,uint64_t index,digest32&out)noexcept{auto&self=*static_cast<impl*>(arg);if(index>=self.table.size())return false;out=self.table[size_t(index)];return true;}
    bool pin_staging(staging_register_callback r,staging_unregister_callback u){std::lock_guard<std::mutex> lock(mutex);return pool->ensure_pinned(r,u,measured);}
    void hash_loop(size_t worker_index)noexcept{
        auto & hasher=*leaf_hashers[worker_index];
        for(;;){slot*selected=nullptr;
            {std::unique_lock<std::mutex>lock(mutex);changed.wait_for(lock,std::chrono::milliseconds(10),[&]{return closing || failed || std::any_of(slots.begin(),slots.end(),[](const slot&s){return s.busy && s.io_done && !s.hashing && !s.ready;});});
                if(closing || failed)return;for(auto&s:slots)if(s.busy && s.io_done && !s.hashing && !s.ready){s.hashing=true;selected=&s;break;}}
            if(!selected)continue;auto&s=*selected;auto*data=s.job.data;
            integrity::borrowed_chunk chunk{data,s.logical,s.index,s.index*expected.chunk_bytes,&pool->reservation};digest32 actual;
            const auto work_start=steady::now();const auto status=hasher.hash(chunk,actual,stopped,this);const auto work_end=steady::now();const double work_elapsed=std::chrono::duration<double,std::milli>(work_end-work_start).count();
            if(options.trace_sink)options.trace_sink(options.trace_data,storage_trace_hash,s.index,s.job.offset,s.logical,monotonic_ns(work_start),monotonic_ns(work_end));
            bool ok=status==integrity::status::ok && integrity::constant_time_equal(actual,table[size_t(s.index)]);
            if(ok)for(size_t i=s.logical;i<s.job.bytes;++i)if(data[i]){ok=false;break;}
            const auto authenticated=steady::now();
            {std::lock_guard<std::mutex>lock(mutex);hash_work+=work_elapsed;const double latency=ms(s.hash_available);hash_latency+=latency;hash_max=std::max(hash_max,latency);++hash_completions;if(!ok)failed=true;else{if(!verified[size_t(s.index)])++authenticated_leaves;verified[size_t(s.index)]=1;s.ready=true;last_authentication=std::max(last_authentication,authenticated);}s.hashing=false;}
            changed.notify_all();
        }
    }
    impl(const std::string&path,const stream_result&wanted,const stream_options&o,bool self_checked=false):options(o),expected(wanted),root(fs::u8path(o.cache_root)),parent(fs::u8path(path).parent_path()){
        measured.setup_path_pin_ms=ms(begin);
        require(same_prefix(parent.name,root.name),"storage source is outside its pinned cache root");
        auto validate_expected=[&]{
            require(expected.format_version==1 && expected.integrity_algorithm==1,"unsupported storage integrity format");
            require(expected.logical_bytes<=options.maximum_logical_bytes,"storage source exceeds caller logical limit");
            require(expected.physical_bytes==frame_size(expected.logical_bytes,expected.chunk_bytes,expected.alignment_bytes),"storage expected geometry mismatch");
            integrity::specification spec;spec.logical_bytes=expected.logical_bytes;spec.chunk_bytes=expected.chunk_bytes;
            require(integrity::valid_specification(spec) && expected.leaf_count==integrity::leaf_count(spec),"storage expected leaf count mismatch");
        };
        if(!self_checked)validate_expected();
        auto stage=steady::now();measured.profile=selected_profile(options);measured.setup_profile_lookup_ms=ms(stage);
        measured.io_mode=self_checked?LLAMA_STORAGE_BUFFERED:measured.profile.read.mode;
        if(!self_checked && expected.alignment_bytes%measured.profile.alignment_bytes!=0)measured.io_mode=LLAMA_STORAGE_BUFFERED;
        stage=steady::now();file.value=CreateFileW((parent.name+leaf_name(fs::u8path(path))).c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,
                    FILE_FLAG_OVERLAPPED|FILE_FLAG_SEQUENTIAL_SCAN|FILE_FLAG_OPEN_REPARSE_POINT|(measured.io_mode==LLAMA_STORAGE_UNBUFFERED?FILE_FLAG_NO_BUFFERING:0),nullptr);
        require(file.value!=INVALID_HANDLE_VALUE,"cannot pin storage source generation");validate_file(file.value,parent.name);
        LARGE_INTEGER bytes={};require(GetFileSizeEx(file.value,&bytes) && bytes.QuadPart>=0,"storage source size unavailable");
        measured.setup_open_validate_ms=ms(stage);
        std::unique_ptr<aligned_bytes> discovery_tail;size_t discovery_bytes=0;uint64_t discovery_offset=0;double discovery_ms=0;
        if(self_checked){
            require(uint64_t(bytes.QuadPart)>=512 && uint64_t(bytes.QuadPart)<=maximum_file_bytes,"storage user file physical bound invalid");
            stage=steady::now();discovery_bytes=size_t(std::min<uint64_t>(uint64_t(bytes.QuadPart),llama_storage_standalone::maximum_footer_bytes));
            discovery_offset=uint64_t(bytes.QuadPart)-discovery_bytes;discovery_tail=std::make_unique<aligned_bytes>(discovery_bytes);
            bootstrap_read(file.value,discovery_tail->data,discovery_bytes,discovery_offset,options);
            llama_storage_standalone::frame_descriptor discovered;
            require(llama_storage_standalone::discover_footer({discovery_tail->data,discovery_bytes},uint64_t(bytes.QuadPart),discovered)==llama_storage_standalone::status::ok,"storage user file footer invalid");
            expected.alignment_bytes=discovered.alignment_bytes;expected.logical_bytes=discovered.logical_bytes;expected.physical_bytes=discovered.physical_bytes;
            expected.chunk_bytes=discovered.chunk_bytes;expected.leaf_count=discovered.leaf_count;expected.root=discovered.root;
            validate_expected();source_provenance=stream_provenance::self_checked_user_file;discovery_ms=ms(stage);
            if(measured.profile.read.mode==LLAMA_STORAGE_UNBUFFERED && expected.alignment_bytes%measured.profile.alignment_bytes==0){
                // Reopen the SAME DATA object by handle, while its original
                // deny-write/delete pin remains held. Never reopen by pathname
                // or relax sharing to change buffered discovery into native I/O.
                stage=steady::now();FILE_ID_INFO before={},after={};
                require(GetFileInformationByHandleEx(file.value,FileIdInfo,&before,sizeof(before))!=FALSE,"storage discovery identity unavailable");
                win_handle unbuffered(ReOpenFile(file.value,GENERIC_READ,FILE_SHARE_READ,
                    FILE_FLAG_OVERLAPPED|FILE_FLAG_SEQUENTIAL_SCAN|FILE_FLAG_OPEN_REPARSE_POINT|FILE_FLAG_NO_BUFFERING));
                require(unbuffered.value!=INVALID_HANDLE_VALUE && GetFileInformationByHandleEx(unbuffered.value,FileIdInfo,&after,sizeof(after)) &&
                    before.VolumeSerialNumber==after.VolumeSerialNumber && std::memcmp(before.FileId.Identifier,after.FileId.Identifier,16)==0,"storage discovery DATA handoff failed");
                validate_file(unbuffered.value,parent.name);file.close();file.value=unbuffered.value;unbuffered.value=INVALID_HANDLE_VALUE;
                measured.io_mode=LLAMA_STORAGE_UNBUFFERED;measured.setup_open_validate_ms+=ms(stage);
            }
        }
        require(uint64_t(bytes.QuadPart)==expected.physical_bytes,"storage physical size mismatch");
        integrity::specification spec;spec.logical_bytes=expected.logical_bytes;spec.chunk_bytes=expected.chunk_bytes;
        stride=size_t(rounded(std::max<uint64_t>(1,std::min(expected.chunk_bytes,expected.logical_bytes)),expected.alignment_bytes));
        // Keep the 8 MiB default's 48 MiB ring allowance when diagnosing
        // smaller integrity leaves. The hash builder accepts at most 64 jobs.
        count=size_t(std::max<uint64_t>(1,std::min<uint64_t>(expected.leaf_count,
            std::min<uint64_t>(64,std::max<uint64_t>(1,48*mib/stride)))));
        const uint64_t table_bytes=expected.leaf_count*32;
        stage=steady::now();metadata=shared_workspace().try_acquire(table_bytes+expected.leaf_count+count*(sizeof(slot)+256)+65536);
        if(!metadata)throw workspace_busy_error("reader metadata reservation unavailable");
        table.resize(size_t(expected.leaf_count));verified.resize(size_t(expected.leaf_count));slots.resize(count);pool=std::make_unique<aligned_bytes>(stride*count,options.reuse_ring_buffers);
        measured.ring_buffer_reuse_count=pool->reused?1:0;
        measured.setup_pool_metadata_ms=ms(stage);
        measured.io_block_bytes=uint32_t(std::max<uint64_t>(expected.alignment_bytes,std::min<uint64_t>(measured.profile.read.block_bytes,expected.chunk_bytes)));
        measured.io_queue_depth=std::max<uint32_t>(1,measured.profile.read.queue_depth);
        stage=steady::now();io=std::make_unique<io_queue>(file.value,false,measured.io_block_bytes,measured.io_queue_depth,count,options);measured.setup_queue_create_ms=ms(stage);
        const uint64_t table_offset=rounded(expected.logical_bytes,expected.alignment_bytes),table_padded=rounded(table_bytes,expected.alignment_bytes);
        // Trusted geometry proves that the padded table and footer are
        // contiguous. Never size this allocation from the on-disk footer.
        const uint64_t metadata_bytes=expected.physical_bytes-table_offset;
        require(metadata_bytes==table_padded+expected.alignment_bytes && metadata_bytes<=MAXDWORD,"storage metadata range exceeds transfer bound");
        stage=steady::now();aligned_bytes auxiliary{size_t(metadata_bytes)};
        measured.setup_frame_aux_allocate_ms=ms(stage);
        const auto frame_read_start=steady::now();
        const bool metadata_cached=discovery_tail && table_offset>=discovery_offset && metadata_bytes<=discovery_bytes &&
            table_offset-discovery_offset<=discovery_bytes-size_t(metadata_bytes);
        // Trusted metadata only: reopen the same pinned DATA object without
        // unbuffered/sequential hints. Payload keeps its calibrated handle.
        win_handle metadata_file;
        measured.metadata_io_mode=measured.io_mode;
        if(!self_checked && !metadata_cached && options.buffer_metadata){
            measured.metadata_buffered_attempted=true;
            FILE_ID_INFO original={},reopened={};
            require(GetFileInformationByHandleEx(file.value,FileIdInfo,&original,sizeof(original))!=FALSE,"storage metadata identity unavailable");
            metadata_file.value=ReOpenFile(file.value,GENERIC_READ,FILE_SHARE_READ,
                FILE_FLAG_OVERLAPPED|FILE_FLAG_RANDOM_ACCESS|FILE_FLAG_OPEN_REPARSE_POINT);
            measured.metadata_buffered_reopen_error=metadata_file.value==INVALID_HANDLE_VALUE?GetLastError():ERROR_SUCCESS;
            if(metadata_file.value!=INVALID_HANDLE_VALUE){
                require(GetFileInformationByHandleEx(metadata_file.value,FileIdInfo,&reopened,sizeof(reopened)) &&
                    original.VolumeSerialNumber==reopened.VolumeSerialNumber &&
                    std::memcmp(original.FileId.Identifier,reopened.FileId.Identifier,16)==0,"storage metadata DATA identity mismatch");
                validate_file(metadata_file.value,parent.name);
                measured.metadata_buffered_succeeded=true;measured.metadata_io_mode=LLAMA_STORAGE_BUFFERED;
            }
        }
        if(metadata_cached)std::memcpy(auxiliary.data,discovery_tail->data+size_t(table_offset-discovery_offset),size_t(metadata_bytes));
        else if(measured.metadata_buffered_succeeded){
            for(size_t done=0;done<size_t(metadata_bytes);){
                const size_t part=std::min<size_t>(65536,size_t(metadata_bytes)-done);
                bootstrap_read(metadata_file.value,auxiliary.data+done,part,table_offset+done,options);
                done+=part;measured.metadata_buffered_read_bytes+=part;
            }
        }
        else exact_io(file.value,io->completion_port(),auxiliary.data,size_t(metadata_bytes),table_offset,false,options,&measured.setup_frame_read_guard_ms);
        metadata_file.close();
        measured.setup_frame_read_ms=ms(frame_read_start);
        const auto frame_validate_start=steady::now();
        const auto*f=auxiliary.data+size_t(table_padded);
        require(get64(f)==frame_magic && get64(f+8)==1 && get64(f+16)==expected.logical_bytes && get64(f+24)==expected.chunk_bytes &&
                get64(f+32)==expected.leaf_count && get64(f+40)==table_offset && get64(f+48)==table_bytes && get64(f+56)==expected.physical_bytes,"storage footer mismatch");
        digest32 stored;std::memcpy(stored.data(),f+64,32);require(integrity::constant_time_equal(stored,expected.root),"storage manifest/root mismatch");
        for(size_t i=96;i<expected.alignment_bytes;++i)require(f[i]==0,"storage footer padding mismatch");
        if(table_bytes)std::memcpy(table.data(),auxiliary.data,size_t(table_bytes));
        for(size_t i=size_t(table_bytes);i<table_padded;++i)require(auxiliary.data[i]==0,"storage table padding mismatch");
        measured.setup_frame_validate_ms=ms(frame_validate_start);
        measured.setup_frame_io_ms=discovery_ms+ms(stage);
        const auto verify_start=steady::now();integrity::digest_source source{expected.leaf_count,table_digest,this,&metadata};
        const auto table_status=integrity::verify_leaf_table(spec,source,expected.root,shared_workspace(),options.abort,options.abort_data);
        require(table_status==integrity::status::ok,"storage leaf table authentication failed");
        measured.verify_ms=ms(verify_start);measured.setup_table_verify_ms=measured.verify_ms;
        measured.read_bytes=uint64_t(discovery_bytes)+(metadata_cached?0:metadata_bytes);
        discovery_tail.reset();
        stage=steady::now();
        const unsigned n=unsigned(std::min<size_t>(count,options.hash_workers?options.hash_workers:std::min<unsigned>(4,std::max<unsigned>(1,std::thread::hardware_concurrency()))));
        worker_memory=shared_workspace().try_acquire(uint64_t(n)*(mib+65536+sizeof(std::unique_ptr<integrity::leaf_hasher>))+64);
        if(!worker_memory)throw workspace_busy_error("reader worker reservation unavailable");
        for(auto&s:slots){s.owner=this;s.job.owner=&s;s.job.completion=io_complete;}
        try{
            leaf_hashers.reserve(n);workers.reserve(n);
            for(unsigned i=0;i<n;++i){integrity::status code;auto hasher=integrity::leaf_hasher::create(spec,shared_workspace(),code);
                require(bool(hasher) && code==integrity::status::ok,"storage reader hash context unavailable");leaf_hashers.push_back(std::move(hasher));}
            io->start();for(unsigned i=0;i<n;++i)workers.emplace_back([this,i]{hash_loop(i);});
        }
        catch(...){cancel();throw;}
        measured.setup_worker_start_ms=ms(stage);
        measured.setup_ms=ms(begin);
    }
    ~impl(){cancel();}
    void check(){require(!failed && !closing && !aborted(options.abort,options.abort_data) && !io->error(),"storage source cancelled or failed integrity/I/O");}
    void schedule(slot&s,uint64_t index){
        s.index=index;s.logical=size_t(std::min<uint64_t>(expected.chunk_bytes,expected.logical_bytes-index*expected.chunk_bytes));s.job.index=index;
        s.busy=true;s.io_done=s.hashing=s.ready=false;s.users=0;
        s.job.data=pool->data+size_t(&s-slots.data())*stride;s.job.offset=index*expected.chunk_bytes;s.job.bytes=size_t(rounded(s.logical,expected.alignment_bytes));s.job.available=steady::now();io->submit(s.job);
    }
    // Caller holds mutex. Prefer unused capacity before evicting verified
    // bytes, then old logical data before any still-useful future leaf.
    slot* available_slot(uint64_t index,const slot*exclude=nullptr,bool include_current=true,bool allow_future=true){
        slot *old=nullptr,*future=nullptr;
        for(auto &s:slots){
            if(&s==exclude)continue;
            if(!s.busy && !s.users)return &s;
            if(!s.ready || !s.io_done || s.hashing || s.users)continue;
            if(s.index<index || (include_current && s.index==index)){
                if(!old || s.index<old->index)old=&s;
            }else if(allow_future && (!future || s.index>future->index))future=&s;
        }
        return old?old:future;
    }
    slot&get(uint64_t index,uint64_t last_prefetch_leaf,bool skip_verified_prefetch=false){
        std::unique_lock<std::mutex>lock(mutex);check();require(index<expected.leaf_count,"storage leaf request outside payload");
        slot*target=nullptr;
        for(auto&s:slots)if(s.busy && s.index==index){target=&s;break;}
        if(!target){
            auto available=[&]()->slot*{return available_slot(index);};
            while(!(target=available())){check();const auto wait_start=steady::now();changed.wait_for(lock,std::chrono::milliseconds(10));measured.slot_wait_ms+=std::chrono::duration<double,std::milli>(steady::now()-wait_start).count();++measured.slot_wait_events;}
            schedule(*target,index);
        }
        // Reserve before any wait releases mutex: another caller must never
        // recycle a newly ready target before this waiter can borrow its bytes.
        ++target->users;
        try {
#ifdef LLAMA_STORAGE_TESTING
        if(auto callback=test_ready_wait_callback.exchange(nullptr,std::memory_order_acq_rel)){
            lock.unlock();
            try{callback(test_ready_wait_data.load(std::memory_order_acquire));}
            catch(...){lock.lock();throw;}
            lock.lock();
        }
#endif
        // Metadata requests name only their demanded leaf; bulk calls bound
        // lookahead to their actual range. Final verification never prefetches
        // a leaf already authenticated by an earlier (possibly sparse) read.
        for(uint64_t future=index+1;future<expected.leaf_count && future<=last_prefetch_leaf && future<index+count;++future){
            if(skip_verified_prefetch && verified[size_t(future)])continue;
            if(std::any_of(slots.begin(),slots.end(),[&](const slot&s){return s.busy && s.index==future;}))continue;
            auto *available=available_slot(index,target,false,false);
            if(!available){
                ++measured.prefetch_no_slot_events;
                measured.prefetch_busy_at_refusal_max=std::max<uint64_t>(measured.prefetch_busy_at_refusal_max,
                    std::count_if(slots.begin(),slots.end(),[](const slot&s){return s.busy;}));
                break;
            }
            schedule(*available,future);++measured.prefetch_scheduled_leaves;
        }
        while(!target->ready){check();const auto wait_start=steady::now();changed.wait_for(lock,std::chrono::milliseconds(10));measured.verified_leaf_wait_ms+=std::chrono::duration<double,std::milli>(steady::now()-wait_start).count();++measured.verified_leaf_wait_events;}
        require(target->busy && target->index==index && target->users,"storage ready-leaf reservation was lost");
        return *target;
        }catch(...){if(target->users)--target->users;changed.notify_all();throw;}
    }
    void release(slot&s,uint64_t last_prefetch_leaf=0,bool consumed_end=false)noexcept{
        {std::lock_guard<std::mutex>lock(mutex);if(s.users)--s.users;
            // Refill after a complete sequential leaf is consumed, before the
            // caller parses/allocates its next payload. Partial-leaf/scalar
            // consumers must retain their current leaf and remain demand-only.
            if(consumed_end && !closing && !failed){
                const uint64_t consumed=s.index;
                for(uint64_t future=consumed+1;future<expected.leaf_count && future<=last_prefetch_leaf && future<=consumed+count;++future){
                    if(std::any_of(slots.begin(),slots.end(),[&](const slot&v){return v.busy && v.index==future;}))continue;
                    auto *available=available_slot(consumed,nullptr,true,false);
                    if(available){
                        try{schedule(*available,future);++measured.prefetch_scheduled_leaves;}
                        catch(...){failed=true;}
                    }
                    break; // At most one bounded tail refill per completed leaf.
                }
            }
        }changed.notify_all();
    }
    void prime(uint64_t view_begin,uint64_t view_end){
        require(view_begin<=view_end && view_end<=expected.logical_bytes,"storage initial hint exceeds its logical view");
        std::lock_guard<std::mutex>lock(mutex);check();
        const uint64_t first=view_begin/expected.chunk_bytes+(view_begin%expected.chunk_bytes!=0);
        // Only complete trusted-view leaves are speculative; global EOF also
        // admits its final padded physical leaf, as before.
        const uint64_t end=view_end/expected.chunk_bytes+
            (view_end==expected.logical_bytes && view_end%expected.chunk_bytes!=0);
        const uint64_t view_leaves=(end>first?end-first:0)+(view_begin%expected.chunk_bytes!=0);
        const uint64_t io_bytes=uint64_t(measured.io_block_bytes)*measured.io_queue_depth;
        const uint64_t io_leaves=io_bytes/expected.chunk_bytes+(io_bytes%expected.chunk_bytes!=0);
        const size_t initial_window=size_t(std::min<uint64_t>(count,
            std::min<uint64_t>(view_leaves,io_leaves+workers.size()+1)));
        size_t idle=size_t(std::count_if(slots.begin(),slots.end(),[](const slot&s){return !s.busy && !s.users;}));
        // Reclaim only enough disjoint, completed slots to start the calibrated
        // I/O/hash window. Spare capacity may retain authenticated metadata for
        // a later component rather than forcing it to be read and hashed twice.
        // This is a pre-prime window, not reserved idle space after scheduling.
        if(view_begin<view_end)for(auto &s:slots){
            if(idle>=initial_window)break;
            const uint64_t at=s.index*expected.chunk_bytes;
            if(s.busy && s.ready && s.io_done && !s.hashing && !s.users &&
                    (at>=view_end || (at<=view_begin && s.logical<=view_begin-at))){
                s.busy=false;s.ready=false;++idle;++measured.prefetch_view_reclaimed_slots;
            }
        }
        // A partial-origin header still needs its demanded boundary leaf.
        // Keep one idle slot for it instead of filling the entire ring ahead.
        if(view_begin%expected.chunk_bytes && idle)--idle;
        if(first<end && !idle)++measured.prime_no_slot_events;
        for(uint64_t index=first;index<end && idle;++index){
            if(std::any_of(slots.begin(),slots.end(),[&](const slot&s){return s.busy && s.index==index;}))continue;
            auto available=std::find_if(slots.begin(),slots.end(),[](const slot&s){return !s.busy;});
            if(available==slots.end())break;schedule(*available,index);--idle;
        }
        check();
    }
    void visit(uint64_t offset,uint64_t bytes,const stream_reader::verified_consumer&consumer,bool bulk_lookahead=true,uint64_t sequential_view_end=0){
        check();
        require(offset<=expected.logical_bytes && bytes<=expected.logical_bytes-offset && bool(consumer),"storage logical range invalid");
        const uint64_t last_requested_leaf=bytes?(offset+bytes-1)/expected.chunk_bytes:0;
        // Speculative logical leaf payloads must fit inside the trusted view. The
        // current request may necessarily authenticate a partial boundary leaf.
        const uint64_t eligible_view_leaves=sequential_view_end/expected.chunk_bytes+
            (sequential_view_end==expected.logical_bytes && sequential_view_end%expected.chunk_bytes!=0);
        const uint64_t last_prefetch_leaf=eligible_view_leaves?std::max(last_requested_leaf,eligible_view_leaves-1):last_requested_leaf;
        while(bytes){const auto index=offset/expected.chunk_bytes;auto&s=get(index,bulk_lookahead?last_prefetch_leaf:index);const size_t within=size_t(offset-index*expected.chunk_bytes),n=size_t(std::min<uint64_t>(bytes,s.logical-within));
            try{const auto start=steady::now();consumer(offset,s.job.data+within,n);const auto end=steady::now();consumer_ms+=std::chrono::duration<double,std::milli>(end-start).count();if(options.trace_sink)options.trace_sink(options.trace_data,storage_trace_copy,s.index,offset,n,monotonic_ns(start),monotonic_ns(end));}catch(...){release(s);throw;}release(s,last_prefetch_leaf,bulk_lookahead && within+n==s.logical);offset+=n;bytes-=n;}check();
    }
    stream_metrics metrics(){stream_metrics result;{std::lock_guard<std::mutex>lock(mutex);result=measured;}result.logical_bytes=expected.logical_bytes;result.physical_bytes=expected.physical_bytes;
        result.read_bytes+=io->bytes();result.read_io_ms=io->duration_ms();result.total_ms=ms(begin);result.copy_ms=consumer_ms;
        io->trace(result);steady::time_point authenticated;bool all_authenticated;
        {std::lock_guard<std::mutex>lock(mutex);result.hash_leaf_work_wall_sum_ms=hash_work;result.hash_completion_mean_ms=hash_completions?hash_latency/hash_completions:0;result.hash_completion_max_ms=hash_max;authenticated=last_authentication;
            all_authenticated=authenticated_leaves==expected.leaf_count && std::all_of(slots.begin(),slots.end(),[](const slot&s){return !s.busy || (s.ready && s.io_done && !s.hashing);});}
        if(all_authenticated && !result.io_pending_requests && !result.io_submitting_requests){const auto complete=io->last_completion();result.authentication_tail_ms=complete==steady::time_point{}?0:std::max(0.0,std::chrono::duration<double,std::milli>(authenticated-complete).count());}
        result.workspace_peak_bytes=shared_workspace().snapshot().peak_reserved_bytes;return result;}
    struct raw_completion_state{std::mutex mutex;std::condition_variable changed;std::vector<unsigned char> done;size_t completed=0;bool failed=false;explicit raw_completion_state(size_t n):done(n,0){}};
    struct raw_completion_slot{raw_completion_state * state=nullptr;size_t index=0;};
    static void raw_complete(void * arg,bool ok)noexcept{auto & slot=*static_cast<raw_completion_slot*>(arg);auto & state=*slot.state;{std::lock_guard<std::mutex> lock(state.mutex);if(!state.done[slot.index]){state.done[slot.index]=1;++state.completed;}if(!ok)state.failed=true;}state.changed.notify_one();}
    stream_metrics diagnostic_raw_read(){
        require(!failed && !closing && !aborted(options.abort,options.abort_data),"raw diagnostic reader is cancelled or failed");{std::lock_guard<std::mutex> lock(mutex);require(std::none_of(slots.begin(),slots.end(),[](const slot & s){return s.busy;}),"raw storage diagnostic requires an idle reader before consumer/prefetch work");}
        require(measured.io_mode==LLAMA_STORAGE_BUFFERED || measured.io_mode==LLAMA_STORAGE_UNBUFFERED,"read-only diagnostic requires a valid pinned I/O mode");
        require(measured.io_mode!=LLAMA_STORAGE_UNBUFFERED || expected.alignment_bytes%measured.profile.alignment_bytes==0,"read-only diagnostic profile alignment mismatch");
        const size_t block=measured.io_block_bytes;const size_t qd=std::max<uint32_t>(1,measured.io_queue_depth);
        require(block>=expected.alignment_bytes && block%expected.alignment_bytes==0,"raw diagnostic block differs from the pinned profile alignment");
        require(qd<=workspace_limit_bytes/block,"raw storage ring exceeds the shared workspace bound");
        auto slot_ticket=shared_workspace().try_acquire(qd*(sizeof(io_job)+sizeof(raw_completion_slot)+sizeof(unsigned char))+256);require(bool(slot_ticket),"raw diagnostic slot workspace is busy");
        FILE_ID_INFO original={},reopened={};require(GetFileInformationByHandleEx(file.value,FileIdInfo,&original,sizeof(original))!=FALSE,"raw diagnostic source identity unavailable");
        win_handle raw(ReOpenFile(file.value,GENERIC_READ,FILE_SHARE_READ,FILE_FLAG_OVERLAPPED|FILE_FLAG_SEQUENTIAL_SCAN|FILE_FLAG_OPEN_REPARSE_POINT|
            (measured.io_mode==LLAMA_STORAGE_UNBUFFERED?FILE_FLAG_NO_BUFFERING:0)));
        require(raw.value!=INVALID_HANDLE_VALUE && GetFileInformationByHandleEx(raw.value,FileIdInfo,&reopened,sizeof(reopened)) &&
            original.VolumeSerialNumber==reopened.VolumeSerialNumber && std::memcmp(original.FileId.Identifier,reopened.FileId.Identifier,16)==0,"raw diagnostic did not reopen the same pinned DATA file");validate_file(raw.value,parent.name);
        aligned_bytes ring(block*qd);raw_completion_state completions(qd);std::vector<raw_completion_slot> bindings(qd);std::vector<io_job> jobs(qd);
        for(size_t i=0;i<qd;++i){bindings[i]={&completions,i};jobs[i].owner=&bindings[i];jobs[i].completion=raw_complete;}
        io_queue raw_io(raw.value,false,block,qd,qd,options,storage_trace_raw_read);raw_io.start();
        const auto started=steady::now();const uint64_t block_count=(expected.physical_bytes+block-1)/block;uint64_t submitted=0,completed=0;size_t active=0;
        auto refill=[&](size_t slot){if(submitted>=block_count)return;auto & job=jobs[slot];job.data=ring.data+slot*block;job.index=submitted;job.offset=submitted*block;job.bytes=size_t(std::min<uint64_t>(block,expected.physical_bytes-job.offset));job.available=steady::now();raw_io.submit(job);++submitted;++active;};
        for(size_t i=0;i<std::min<uint64_t>(qd,block_count);++i)refill(i);
        while(completed<block_count){size_t slot=qd;{std::unique_lock<std::mutex> lock(completions.mutex);completions.changed.wait(lock,[&]{return completions.completed!=0 || completions.failed;});if(completions.failed)throw std::runtime_error("raw diagnostic read failed");for(size_t i=0;i<qd;++i)if(completions.done[i]){slot=i;completions.done[i]=0;--completions.completed;break;}}
            require(slot<qd && active,"raw diagnostic completion state invalid");--active;++completed;refill(slot);
        }
        raw_io.drain();require(!failed && !closing && !aborted(options.abort,options.abort_data),"raw diagnostic reader is cancelled or failed");
        raw_io.cancel_and_drain();stream_metrics result;result.logical_bytes=expected.logical_bytes;result.physical_bytes=expected.physical_bytes;
        result.read_bytes=raw_io.bytes();result.profile=measured.profile;result.io_mode=measured.io_mode;result.io_block_bytes=uint32_t(block);result.io_queue_depth=uint32_t(qd);
        result.total_ms=std::chrono::duration<double,std::milli>(steady::now()-started).count();result.read_io_ms=raw_io.duration_ms();
        result.workspace_peak_bytes=shared_workspace().snapshot().peak_reserved_bytes;raw_io.trace(result);return result;
    }
    stream_metrics verify(){check();for(uint64_t i=0;i<expected.leaf_count;++i){bool done;{std::lock_guard<std::mutex>lock(mutex);done=verified[size_t(i)]!=0;}if(!done){auto&s=get(i,expected.leaf_count-1,true);release(s);}}check();auto result=metrics();if(!verification_recorded){record_stream_transfer(result,LLAMA_STORAGE_READ,true,stream_transfer_stage::fully_verified,"all payload leaves verified; logical publication belongs to caller");verification_recorded=true;}return result;}
    void cancel()noexcept{closing=true;changed.notify_all();if(io)io->cancel_and_drain();for(auto&worker:workers)if(worker.joinable())worker.join();if(!verification_recorded && io && file.value!=INVALID_HANDLE_VALUE){verification_recorded=true;try{auto result=metrics();record_stream_transfer(result,LLAMA_STORAGE_READ,false,stream_transfer_stage::failed_or_cancelled,"reader cancelled or incomplete; no logical publication");}catch(...){}}file.close();}
};

stream_reader::stream_reader(std::unique_ptr<impl>p):state(std::move(p)){}
std::unique_ptr<stream_reader>stream_reader::open(const std::string&path,const stream_result&expected,const stream_options&o){return std::unique_ptr<stream_reader>(new stream_reader(std::make_unique<impl>(path,expected,o)));}
std::unique_ptr<stream_reader>stream_reader::open_self_checked_user_file(const std::string&path,const stream_options&o){return std::unique_ptr<stream_reader>(new stream_reader(std::make_unique<impl>(path,stream_result{},o,true)));}
stream_reader::~stream_reader()=default;
uint64_t stream_reader::logical_size()const noexcept{return state->expected.logical_bytes;}
stream_result stream_reader::descriptor()const{return state->expected;}
stream_provenance stream_reader::provenance()const noexcept{return state->source_provenance;}
void stream_reader::read_at(uint64_t offset,void*destination,size_t bytes){require(destination || !bytes,"null storage metadata destination");{std::lock_guard<std::mutex>lock(state->mutex);++state->measured.read_at_calls;}auto*out=(unsigned char*)destination;const auto begin=offset;state->visit(offset,bytes,[&](uint64_t at,const unsigned char*data,size_t n){std::memcpy(out+size_t(at-begin),data,n);},false);}
void stream_reader::visit_verified(uint64_t offset,uint64_t bytes,const verified_consumer&consumer){{std::lock_guard<std::mutex>lock(state->mutex);++state->measured.visit_verified_calls;}state->visit(offset,bytes,consumer);}
void stream_reader::visit_verified_sequential(uint64_t offset,uint64_t bytes,uint64_t view_begin,uint64_t view_end,const verified_consumer&consumer){
    require(view_begin<=view_end && view_end<=state->expected.logical_bytes && offset>=view_begin && offset<=view_end && bytes<=view_end-offset,"storage sequential hint exceeds its logical view");
    {std::lock_guard<std::mutex>lock(state->mutex);++state->measured.visit_verified_calls;}state->visit(offset,bytes,consumer,true,view_end);
}
stream_metrics stream_reader::verify_all(){return state->verify();}
void stream_reader::prefetch_view_begin(uint64_t view_begin,uint64_t view_end){state->prime(view_begin,view_end);}
stream_metrics stream_reader::metrics()const{return state->metrics();}
bool stream_reader::pin_staging(staging_register_callback r,staging_unregister_callback u){return state->pin_staging(r,u);}
void stream_reader::cancel_and_drain()noexcept{state->cancel();}
stream_metrics stream_reader::diagnostic_raw_read(){return state->diagnostic_raw_read();}
#else
uint64_t stream_physical_size_bound(uint64_t,const stream_options&){throw std::runtime_error("native IOCP storage is unavailable; use legacy buffered storage");}
struct stream_writer::impl{};struct stream_reader::impl{};
stream_writer::stream_writer(std::unique_ptr<impl>p):state(std::move(p)){}stream_writer::~stream_writer()=default;
std::unique_ptr<stream_writer>stream_writer::create(const std::string&,const stream_options&){throw std::runtime_error("native IOCP writer unavailable");}
mutable_buffer stream_writer::acquire_buffer(){throw std::runtime_error("native IOCP writer unavailable");}
void stream_writer::commit_buffer(size_t){throw std::runtime_error("native IOCP writer unavailable");}bool stream_writer::pin_staging(staging_register_callback,staging_unregister_callback){return false;}void stream_writer::append(const void*,size_t){throw std::runtime_error("native IOCP writer unavailable");}
stream_result stream_writer::finish(){throw std::runtime_error("native IOCP writer unavailable");}void stream_writer::publish_as(const std::string&){throw std::runtime_error("native IOCP writer unavailable");}void stream_writer::cancel_and_drain()noexcept{}
stream_reader::stream_reader(std::unique_ptr<impl>p):state(std::move(p)){}stream_reader::~stream_reader()=default;
std::unique_ptr<stream_reader>stream_reader::open(const std::string&,const stream_result&,const stream_options&){throw std::runtime_error("native IOCP reader unavailable");}
std::unique_ptr<stream_reader>stream_reader::open_self_checked_user_file(const std::string&,const stream_options&){throw std::runtime_error("native IOCP reader unavailable");}
stream_result stream_reader::descriptor()const{return {};}
stream_provenance stream_reader::provenance()const noexcept{return stream_provenance::expected_root;}
uint64_t stream_reader::logical_size()const noexcept{return 0;}void stream_reader::read_at(uint64_t,void*,size_t){throw std::runtime_error("native IOCP reader unavailable");}
void stream_reader::visit_verified(uint64_t,uint64_t,const verified_consumer&){throw std::runtime_error("native IOCP reader unavailable");}stream_metrics stream_reader::verify_all(){throw std::runtime_error("native IOCP reader unavailable");}stream_metrics stream_reader::metrics()const{return {};}
void stream_reader::visit_verified_sequential(uint64_t,uint64_t,uint64_t,uint64_t,const verified_consumer&){throw std::runtime_error("native IOCP reader unavailable");}
void stream_reader::prefetch_view_begin(uint64_t,uint64_t){throw std::runtime_error("native IOCP reader unavailable");}
bool stream_reader::pin_staging(staging_register_callback,staging_unregister_callback){return false;}
stream_metrics stream_reader::diagnostic_raw_read(){throw std::runtime_error("native IOCP storage is unavailable");}
void stream_reader::cancel_and_drain()noexcept{}
#endif
}
