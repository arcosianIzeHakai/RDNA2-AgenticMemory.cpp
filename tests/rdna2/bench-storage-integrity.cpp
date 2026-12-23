// CPU-only borrowed-input CNG scaling component. Default invocation prepares
// only; --execute is explicit. No files/models/IOCP/storage load is generated.
#include "llama-storage-integrity.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bcrypt.h>
#include <psapi.h>
#endif
namespace integrity=llama_storage_integrity;
using clock_type=std::chrono::steady_clock;
constexpr uint64_t input_bytes=128ull*1024*1024;
constexpr uint64_t outer_available_floor=2ull*1024*1024*1024;
constexpr uint64_t commit_floor=192ull*1024*1024;
static double elapsed(clock_type::time_point start){return std::chrono::duration<double>(clock_type::now()-start).count();}
static void require(bool value,const char * message){if(!value)throw std::runtime_error(message);}
#if defined(_WIN32)
static uint64_t ticks(FILETIME f){return (uint64_t(f.dwHighDateTime)<<32)|f.dwLowDateTime;}
static double process_cpu_seconds(){FILETIME c,e,k,u;require(GetProcessTimes(GetCurrentProcess(),&c,&e,&k,&u)!=FALSE,"process CPU timer unavailable");return double(ticks(k)+ticks(u))*1e-7;}
struct sample {uint64_t rss=0,available=0,commit=0,reserved=0;};
static sample resources(){
    MEMORYSTATUSEX m={};m.dwLength=sizeof(m);PROCESS_MEMORY_COUNTERS p={};p.cb=sizeof(p);PERFORMANCE_INFORMATION c={};c.cb=sizeof(c);
    require(GlobalMemoryStatusEx(&m) && GetProcessMemoryInfo(GetCurrentProcess(),&p,sizeof(p)) && GetPerformanceInfo(&c,sizeof(c)),"resource sampler unavailable");
    return {uint64_t(p.WorkingSetSize),uint64_t(m.ullAvailPhys),uint64_t(c.CommitLimit-c.CommitTotal)*uint64_t(c.PageSize),llama_storage::shared_workspace().snapshot().reserved_bytes};
}
struct resource_guard {
    std::atomic<bool> stop{false},violation{false};std::thread sampler;
    std::atomic<uint64_t> peak_rss{0},peak_reserved{0},minimum_available{UINT64_MAX},minimum_commit{UINT64_MAX};
    static void maximum(std::atomic<uint64_t> & target,uint64_t n){auto old=target.load();while(n>old && !target.compare_exchange_weak(old,n)){};}
    static void minimum(std::atomic<uint64_t> & target,uint64_t n){auto old=target.load();while(n<old && !target.compare_exchange_weak(old,n)){};}
    void capture()noexcept{try{const auto r=resources();maximum(peak_rss,r.rss);maximum(peak_reserved,r.reserved);minimum(minimum_available,r.available);minimum(minimum_commit,r.commit);
        if(r.rss>llama_storage::workspace_limit_bytes || r.reserved>llama_storage::workspace_limit_bytes || r.available<outer_available_floor || r.commit<commit_floor)violation=true;
    }catch(...){violation=true;}}
    resource_guard(){capture();sampler=std::thread([this]{while(!stop){capture();std::this_thread::sleep_for(std::chrono::milliseconds(10));}});}
    ~resource_guard(){close();}
    void close(){stop=true;if(sampler.joinable())sampler.join();capture();}
    static bool aborted(void * pointer)noexcept{return static_cast<resource_guard *>(pointer)->violation.load();}
};
struct input_buffer {
    llama_storage::workspace_ticket ticket;
    unsigned char * data=nullptr;
    input_buffer():ticket(llama_storage::shared_workspace().try_acquire(input_bytes)){
        require(bool(ticket),"borrowed input budget refused");data=static_cast<unsigned char *>(VirtualAlloc(nullptr,input_bytes,MEM_RESERVE|MEM_COMMIT,PAGE_READWRITE));require(data!=nullptr,"input allocation failed");
    }
    ~input_buffer(){if(data)VirtualFree(data,0,MEM_RELEASE);}
};
static std::string stamp(const input_buffer & input){
    struct cleanup {BCRYPT_ALG_HANDLE algorithm=nullptr;BCRYPT_HASH_HANDLE hash=nullptr;std::vector<unsigned char> object;
        ~cleanup(){if(hash)BCryptDestroyHash(hash);if(algorithm)BCryptCloseAlgorithmProvider(algorithm,0);}} state;
    require(BCryptOpenAlgorithmProvider(&state.algorithm,BCRYPT_SHA256_ALGORITHM,nullptr,0)>=0,"stamp provider failure");
    ULONG bytes=0,got=0;require(BCryptGetProperty(state.algorithm,BCRYPT_OBJECT_LENGTH,reinterpret_cast<PUCHAR>(&bytes),sizeof(bytes),&got,0)>=0 && bytes && bytes<65536,"stamp context bound");
    // Covered by the driver's2MiB metadata reservation, before any case timer.
    state.object.resize(bytes);unsigned char digest[32];
    require(BCryptCreateHash(state.algorithm,&state.hash,state.object.data(),bytes,nullptr,0,0)>=0,"stamp hash failure");
    require(BCryptHashData(state.hash,input.data,static_cast<ULONG>(input_bytes),0)>=0 && BCryptFinishHash(state.hash,digest,32,0)>=0,"stamp update failure");
    BCryptDestroyHash(state.hash);state.hash=nullptr;
    const char * digits="0123456789abcdef";std::string result;result.reserve(64);for(unsigned char c:digest){result+=digits[c>>4];result+=digits[c&15];}return result;
}
static std::string hex(const integrity::digest32 & d){const char * x="0123456789abcdef";std::string s;for(auto c:d){s+=x[c>>4];s+=x[c&15];}return s;}
struct completions {
    std::atomic<uint64_t> count{0};std::atomic<bool> failed{false};
    std::mutex mutex;std::condition_variable changed;
    std::vector<integrity::digest32> table;
    explicit completions(uint64_t n):table(static_cast<size_t>(n)){}
    static void done(void * p,integrity::status code,uint64_t index,const integrity::digest32 * d)noexcept{
        auto & self=*static_cast<completions *>(p);if(code!=integrity::status::ok || !d || index>=self.table.size())self.failed=true;
        else self.table[static_cast<size_t>(index)]=*d;
        {std::lock_guard<std::mutex>lock(self.mutex);++self.count;}self.changed.notify_all();
    }
};
static void run(const input_buffer & input,const std::string & input_sha,unsigned workers,uint64_t chunk,unsigned repeat,integrity::digest32 & reference,bool & have_reference){
    auto & workspace=llama_storage::shared_workspace();completions done(input_bytes/chunk);resource_guard guard;
    require(!guard.violation,"resource guard refused hash case");
    integrity::specification spec{1,1,chunk,input_bytes};integrity::options options;options.workers=workers;options.queue_limit=8;options.abort=resource_guard::aborted;options.abort_data=&guard;
    integrity::status code;const double setup_cpu=process_cpu_seconds();const auto setup_start=clock_type::now();
    auto builder=integrity::builder::create(spec,workspace,options,code);const double setup_s=elapsed(setup_start),setup_cpu_s=process_cpu_seconds()-setup_cpu;
    require(bool(builder) && code==integrity::status::ok,"CNG builder setup failed");guard.capture();
    const double cpu_start=process_cpu_seconds();const auto start=clock_type::now();double backpressure_wait_s=0;
    for(uint64_t i=0;i<input_bytes/chunk;++i){
        integrity::borrowed_chunk borrowed{input.data+i*chunk,static_cast<size_t>(chunk),i,i*chunk,&input.ticket};
        for(;;){const auto observed=done.count.load();code=builder->try_submit(borrowed,completions::done,&done);if(code==integrity::status::ok)break;
            require(code==integrity::status::backpressure,"hash submission failed");require(!guard.violation,"hash resource guard triggered");
            const auto wait=clock_type::now();std::unique_lock<std::mutex>lock(done.mutex);
            done.changed.wait_for(lock,std::chrono::milliseconds(20),[&]{return done.count.load()!=observed || done.failed.load() || guard.violation.load();});
            backpressure_wait_s+=elapsed(wait);
        }
    }
    const double submit_s=elapsed(start);const auto finish_start=clock_type::now();const auto result=builder->finish();const double finish_wait_s=elapsed(finish_start),wall_s=elapsed(start),cpu_s=process_cpu_seconds()-cpu_start;
    require(result.code==integrity::status::ok && !done.failed && done.count==input_bytes/chunk,"hash completeness failed");
    if(have_reference)require(integrity::constant_time_equal(result.root,reference),"worker-count/repeat root disagreement");else{reference=result.root;have_reference=true;}
    guard.capture();const auto teardown_start=clock_type::now();const double teardown_cpu=process_cpu_seconds();builder.reset();const double teardown_s=elapsed(teardown_start),teardown_cpu_s=process_cpu_seconds()-teardown_cpu;
    guard.close();require(!guard.violation,"resource guard triggered during hash case");
    std::printf("{\"chunk_bytes\":%llu,\"workers_requested\":%u,\"repeat\":%u,\"input_bytes\":%llu,\"input_sha256\":\"%s\",\"root\":\"%s\",\"builder_setup_wall_s\":%.9f,\"builder_setup_process_cpu_s\":%.9f,\"hash_wall_s\":%.9f,\"hash_process_cpu_s\":%.9f,\"submit_wall_s\":%.9f,\"finish_wait_wall_s\":%.9f,\"backpressure_wait_wall_s\":%.9f,\"teardown_wall_s\":%.9f,\"teardown_process_cpu_s\":%.9f,\"decimal_MBps\":%.6f,\"contexts_created_measured\":null,\"per_worker_hash_cpu_s\":null,\"peak_process_resident_bytes\":%llu,\"peak_shared_reserved_bytes\":%llu,\"minimum_windows_available_bytes\":%llu,\"minimum_system_commit_headroom_bytes\":%llu,\"guard_passed\":true,\"leaf_completion_count\":%llu}\n",
        (unsigned long long)chunk,workers,repeat,(unsigned long long)input_bytes,input_sha.c_str(),hex(result.root).c_str(),setup_s,setup_cpu_s,wall_s,cpu_s,submit_s,finish_wait_s,backpressure_wait_s,teardown_s,teardown_cpu_s,double(input_bytes)/wall_s/1e6,
        (unsigned long long)guard.peak_rss.load(),(unsigned long long)guard.peak_reserved.load(),(unsigned long long)guard.minimum_available.load(),(unsigned long long)guard.minimum_commit.load(),(unsigned long long)done.count.load());std::fflush(stdout);
}
#endif
int main(int argc,char ** argv){
    bool execute=false;unsigned repeats=3;
    for(int i=1;i<argc;++i){if(std::string(argv[i])=="--execute")execute=true;else if(std::string(argv[i])=="--repeats" && i+1<argc){repeats=static_cast<unsigned>(std::stoul(argv[++i]));if(!repeats || repeats>3)return 2;}else return 2;}
    if(!execute){std::puts("{\"prepared\":true,\"executed\":false,\"input_bytes\":134217728,\"chunk_sizes_MiB\":[8,16],\"worker_counts\":[1,2,4,8],\"scope\":\"CPU hash scaling only; not disk/runtime95%gate\"}");return 0;}
#if !defined(_WIN32)
    std::fputs("CNG component requires Windows\n",stderr);return 77;
#else
    try {
        auto metadata=llama_storage::shared_workspace().try_acquire(2*1024*1024);require(bool(metadata),"driver metadata budget refused");
        const auto initial=resources();require(initial.available>=outer_available_floor+input_bytes && initial.commit>=commit_floor+input_bytes,"initial hash fixture admission refused");
        input_buffer input;const auto initialize=clock_type::now();require(BCryptGenRandom(nullptr,input.data,static_cast<ULONG>(input_bytes),BCRYPT_USE_SYSTEM_PREFERRED_RNG)>=0,"input random initialization failed");const auto input_sha=stamp(input);
        std::printf("{\"scope\":\"Warm resident identical borrowed random input; CPU caches uncontrolled; process CPU includes submission/reduction/sampler; no hardware-SHA instruction trace or end-to-end storage claim\",\"backpressure_wait_mechanism\":\"completion_notified_cv\",\"initialization_and_stamp_s_excluded\":%.9f,\"input_sha256\":\"%s\",\"repeats_per_configuration\":%u,\"source_context_counter_instrumented\":false}\n",elapsed(initialize),input_sha.c_str(),repeats);
        for(uint64_t chunk:{8ull*1024*1024,16ull*1024*1024}){integrity::digest32 reference{};bool have=false;for(unsigned worker:{1u,2u,4u,8u})for(unsigned repeat=1;repeat<=repeats;++repeat)run(input,input_sha,worker,chunk,repeat,reference,have);}
        std::printf("{\"completed\":true,\"cases\":%u,\"executed\":true,\"no_disk_or_GPU_work\":true}\n",8*repeats);return 0;
    }catch(const std::exception & e){std::fprintf(stderr,"hash scaling component failed: %s\n",e.what());return 1;}
#endif
}
