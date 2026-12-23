// Explicitly invoked CPU MEMORY-state component fixture. No loaded model,
// llama_context C API, inference, GPU, server checkpoints or preset mutation.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "llama-kv-cache.h"
#include "llama-model.h"
#include "llama-io-storage.h"
#include "llama-storage-integrity.h"
#include "ggml-cpu.h"
#include "nlohmann/json.hpp"
#include <windows.h>
#include <psapi.h>
#include <bcrypt.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <thread>

namespace fs=std::filesystem;
namespace integrity=llama_storage_integrity;
using namespace llama_storage;
using json=nlohmann::json;
using clock_type=std::chrono::steady_clock;
constexpr uint32_t capacity_cells=500224,layers_count=12,kv_heads=8,head_width=32;
constexpr uint64_t native_rss_limit=14000000000ull,native_available_floor=512ull*1024*1024;
constexpr uint64_t native_commit_floor=192ull*1024*1024,outer_available_floor=2ull*1024*1024*1024;
constexpr size_t tile_limit=1024*1024;
static void require(bool ok,const char *reason){if(!ok)throw std::runtime_error(reason);}
static double milliseconds(clock_type::time_point at){return std::chrono::duration<double,std::milli>(clock_type::now()-at).count();}
static std::string hex(const digest32 &value){static constexpr char chars[]="0123456789abcdef";std::string text;for(auto b:value){text+=chars[b>>4];text+=chars[b&15];}return text;}

struct memory_sample {
    uint64_t rss=0,available=0,commit_free=0;
    bool valid=false;
};
static memory_sample sample_memory()noexcept{
    MEMORYSTATUSEX memory={};memory.dwLength=sizeof(memory);PROCESS_MEMORY_COUNTERS process={};PERFORMANCE_INFORMATION performance={};
    memory_sample out;
    if(!GlobalMemoryStatusEx(&memory) || !GetProcessMemoryInfo(GetCurrentProcess(),&process,sizeof(process)) ||
       !GetPerformanceInfo(&performance,sizeof(performance)) || performance.CommitLimit<performance.CommitTotal ||
       !performance.PageSize || performance.CommitLimit-performance.CommitTotal>UINT64_MAX/performance.PageSize)return out;
    out={process.WorkingSetSize,memory.ullAvailPhys,uint64_t(performance.CommitLimit-performance.CommitTotal)*performance.PageSize,true};return out;
}
static bool admits(const memory_sample &m,uint64_t incoming,bool outer)noexcept{
    const uint64_t floor=outer?outer_available_floor:native_available_floor;
    return m.valid && m.rss<=native_rss_limit && incoming<=native_rss_limit-m.rss &&
        m.available>=floor && incoming<=m.available-floor && m.commit_free>=native_commit_floor && incoming<=m.commit_free-native_commit_floor;
}
static json memory_json(const memory_sample &m){return { {"valid",m.valid},{"rss_bytes",m.rss},{"windows_available_bytes",m.available},{"system_commit_free_bytes",m.commit_free} };}
// The outer reserve is an independent fixture guard, not a change to native
// engine thresholds. Polling is outside timed producer/parser calls.
class resource_guard {
    workspace_ticket ticket;
    std::atomic<bool> ending{false},cancelled{false};std::thread monitor;
    std::atomic<uint64_t> rss_peak{0},available_min{UINT64_MAX},commit_min{UINT64_MAX};
    std::atomic<uint64_t> poll_samples{0},admission_samples{0},invalid_samples{0},native_violations{0},outer_violations{0},admission_refusals{0};
    static void maximum(std::atomic<uint64_t> &value,uint64_t sample){auto old=value.load();while(old<sample && !value.compare_exchange_weak(old,sample)){} }
    static void minimum(std::atomic<uint64_t> &value,uint64_t sample){auto old=value.load();while(old>sample && !value.compare_exchange_weak(old,sample)){} }
    void observe(const memory_sample &sample,bool polling){
        if(polling)++poll_samples;else ++admission_samples;
        if(!sample.valid){++invalid_samples;cancelled=true;return;}
        maximum(rss_peak,sample.rss);minimum(available_min,sample.available);minimum(commit_min,sample.commit_free);
        if(!admits(sample,0,false)){++native_violations;cancelled=true;}
        if(!admits(sample,0,true)){++outer_violations;cancelled=true;}
    }
public:
    resource_guard():ticket(shared_workspace().try_acquire(1024*1024+4096)){
        require(bool(ticket),"fixture monitor workspace refused");check(0);
        monitor=std::thread([this]{while(!ending.load()){observe(sample_memory(),true);std::this_thread::sleep_for(std::chrono::milliseconds(20));}});
    }
    ~resource_guard(){ending=true;if(monitor.joinable())monitor.join();}
    void check(uint64_t incoming){const auto sample=sample_memory();observe(sample,false);
        if(!admits(sample,incoming,false)){++admission_refusals;throw std::runtime_error("native14GB/512MiB/commit admission refused");}
        if(!admits(sample,incoming,true)){++admission_refusals;throw std::runtime_error("outer2GiB Windows available reserve refused");}
        if(cancelled.load()){++admission_refusals;throw std::runtime_error("resource guard previously observed a threshold violation");}
    }
    json snapshot()const{return {{"poll_interval_ms",20},{"poll_samples",poll_samples.load()},{"admission_samples",admission_samples.load()},
        {"invalid_samples",invalid_samples.load()},{"rss_peak_bytes",rss_peak.load()},{"windows_available_min_bytes",available_min.load()},
        {"system_commit_free_min_bytes",commit_min.load()},{"native_threshold_violations",native_violations.load()},{"outer_reserve_violations",outer_violations.load()},
        {"admission_refusals",admission_refusals.load()},{"cancelled",cancelled.load()},{"scope","cumulative discrete samples including untimed setup/readback; not continuous extrema"}};}
    static bool abort(void *arg)noexcept{return static_cast<resource_guard*>(arg)->cancelled.load();}
};

struct owned_handle {
    HANDLE value=INVALID_HANDLE_VALUE;
    ~owned_handle(){if(value!=INVALID_HANDLE_VALUE)CloseHandle(value);}
    owned_handle()=default;owned_handle(const owned_handle&)=delete;owned_handle&operator=(const owned_handle&)=delete;
};
class directory_pins {
    workspace_ticket ticket;
    std::vector<std::unique_ptr<owned_handle>> handles;
public:
    explicit directory_pins(const fs::path &input):ticket(shared_workspace().try_acquire(256*1024)){
        require(bool(ticket),"fixture directory pin workspace refused");
        std::vector<wchar_t> full(32768);const DWORD n=GetFullPathNameW(input.c_str(),DWORD(full.size()),full.data(),nullptr);
        require(n>=3 && n<full.size() && full[1]==L':' && full[2]==L'\\' && (full[0]==L'D' || full[0]==L'd'),"fixture directory must resolve on local D");
        std::wstring path(full.data(),n);while(path.size()>3 && path.back()==L'\\')path.pop_back();handles.reserve(256);
        for(size_t end=3;;){require(handles.size()<handles.capacity(),"fixture directory ancestor limit exceeded");
            auto handle=std::make_unique<owned_handle>();handle->value=CreateFileW(path.substr(0,end).c_str(),FILE_READ_ATTRIBUTES,FILE_SHARE_READ|FILE_SHARE_WRITE,nullptr,OPEN_EXISTING,FILE_FLAG_BACKUP_SEMANTICS|FILE_FLAG_OPEN_REPARSE_POINT,nullptr);
            FILE_ATTRIBUTE_TAG_INFO attributes={};require(handle->value!=INVALID_HANDLE_VALUE && GetFileInformationByHandleEx(handle->value,FileAttributeTagInfo,&attributes,sizeof(attributes)) &&
                (attributes.FileAttributes&FILE_ATTRIBUTE_DIRECTORY) && !(attributes.FileAttributes&FILE_ATTRIBUTE_REPARSE_POINT),"fixture ancestor is unavailable or reparse");
            handles.push_back(std::move(handle));if(end==path.size())break;const auto next=path.find(L'\\',end+1);end=next==std::wstring::npos?path.size():next;
        }
    }
};
class seed_tile {
    // The pinned, shared input is never modified/deleted by this fixture.
    workspace_ticket ticket;
    owned_handle file;
public:
    std::vector<unsigned char> bytes;
    std::string sha256;
    double byte_entropy_bits=0;
    seed_tile(const fs::path &path,const std::string &expected):ticket(shared_workspace().try_acquire(tile_limit+128*1024)){
        require(bool(ticket),"seed tile workspace refused");require(path.root_name()==L"D:","seed must be on D");
        file.value=CreateFileW(path.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_FLAG_OPEN_REPARSE_POINT,nullptr);
        require(file.value!=INVALID_HANDLE_VALUE,"cannot pin shared seed tile");
        FILE_ATTRIBUTE_TAG_INFO attributes={};LARGE_INTEGER size={};
        require(GetFileInformationByHandleEx(file.value,FileAttributeTagInfo,&attributes,sizeof(attributes)) &&
            !(attributes.FileAttributes&(FILE_ATTRIBUTE_DIRECTORY|FILE_ATTRIBUTE_REPARSE_POINT|FILE_ATTRIBUTE_COMPRESSED|FILE_ATTRIBUTE_SPARSE_FILE)) &&
            GetFileSizeEx(file.value,&size) && size.QuadPart>0 && size.QuadPart<=tile_limit && size.QuadPart%34==0,"seed must be regular, nonsparse, uncompressed valid-Q8 tile <=1MiB");
        bytes.resize(size_t(size.QuadPart));DWORD read=0;require(ReadFile(file.value,bytes.data(),DWORD(bytes.size()),&read,nullptr) && read==bytes.size(),"seed tile read failed");
        for(size_t at=0;at<bytes.size();at+=34){const uint16_t scale=uint16_t(bytes[at])|(uint16_t(bytes[at+1])<<8);require((scale&0x7c00)!=0x7c00,"seed Q8_0 FP16 scale is not finite");}
        std::array<uint64_t,256> histogram={};for(auto b:bytes)++histogram[b];
        for(auto count:histogram)if(count){const double p=double(count)/bytes.size();byte_entropy_bits-=p*std::log2(p);}
        require(byte_entropy_bits>=7.0,"shared seed tile lacks required high byte entropy");
        BCRYPT_ALG_HANDLE algorithm=nullptr;BCRYPT_HASH_HANDLE hash=nullptr;std::vector<unsigned char> object;
        try{
            require(BCryptOpenAlgorithmProvider(&algorithm,BCRYPT_SHA256_ALGORITHM,nullptr,0)>=0,"seed SHA provider failed");
            DWORD object_bytes=0,returned=0;require(BCryptGetProperty(algorithm,BCRYPT_OBJECT_LENGTH,reinterpret_cast<PUCHAR>(&object_bytes),sizeof(object_bytes),&returned,0)>=0 && object_bytes<=64*1024,"seed SHA object exceeds reservation");
            object.resize(object_bytes);digest32 digest;
            require(BCryptCreateHash(algorithm,&hash,object.data(),object_bytes,nullptr,0,0)>=0 && BCryptHashData(hash,bytes.data(),ULONG(bytes.size()),0)>=0 && BCryptFinishHash(hash,digest.data(),ULONG(digest.size()),0)>=0,"seed SHA failed");
            BCryptDestroyHash(hash);hash=nullptr;BCryptCloseAlgorithmProvider(algorithm,0);algorithm=nullptr;sha256=hex(digest);
        }catch(...){if(hash)BCryptDestroyHash(hash);if(algorithm)BCryptCloseAlgorithmProvider(algorithm,0);throw;}
        require(expected.size()==64 && sha256==expected,"shared seed SHA256 mismatch");
    }
};

class counted_sink : public llama_io_write_i {
protected:
    size_t written=0;
    void add(size_t n){require(n<=SIZE_MAX-written,"native state count overflow");written+=n;}
public:
    uint64_t tensor_bytes=0,tensor_ranges=0;
    void write(const void*,size_t n)override{add(n);}
    void write_tensor(ggml_tensor*,size_t,size_t n)override{add(n);tensor_bytes+=n;++tensor_ranges;}
    size_t n_bytes()override{return written;}
};
class tile_sweep final : public counted_sink {
    const seed_tile &seed;resource_guard &guard;bool initialize;
    workspace_ticket ticket;std::vector<unsigned char> scratch;
public:
    tile_sweep(const seed_tile &seed,resource_guard &guard,bool initialize):seed(seed),guard(guard),initialize(initialize),ticket(shared_workspace().try_acquire(tile_limit+256)){
        require(bool(ticket),"native tensor sweep workspace refused");if(!initialize)scratch.resize(tile_limit);
    }
    void write_tensor(ggml_tensor *tensor,size_t offset,size_t bytes)override{
        require(tensor && tensor->type==GGML_TYPE_Q8_0 && offset<=ggml_nbytes(tensor) && bytes<=ggml_nbytes(tensor)-offset,"fixture tensor geometry/range mismatch");
        counted_sink::write_tensor(tensor,offset,bytes);
        for(size_t done=0;done<bytes;){guard.check(0);const size_t at=(offset+done)%seed.bytes.size(),n=std::min({tile_limit,bytes-done,seed.bytes.size()-at});
            if(initialize)ggml_backend_tensor_set(tensor,seed.bytes.data()+at,offset+done,n);
            else{ggml_backend_tensor_get(tensor,scratch.data(),offset+done,n);require(std::memcmp(scratch.data(),seed.bytes.data()+at,n)==0,"restored Q8 tensor bytes differ from shared seed");}
            done+=n;
        }
    }
};

// Independent sequential prehash of the ACTUAL native serializer stream;
// this is untimed oracle work, never a synthetic-body checksum or save timer.
class merkle_sink final : public llama_io_write_i {
    integrity::specification spec;
    workspace_ticket ticket;
    std::vector<unsigned char> buffer;
    std::vector<digest32> digests;
    resource_guard &guard;
    uint64_t written=0,index=0;size_t filled=0;
    void flush(){if(!filled)return;require(index<digests.size(),"canonical Merkle leaf overflow");integrity::borrowed_chunk chunk{buffer.data(),filled,index,index*spec.chunk_bytes,&ticket};
        require(integrity::hash_leaf(spec,chunk,shared_workspace(),digests[size_t(index)],resource_guard::abort,&guard)==integrity::status::ok,"canonical native leaf hash failed");++index;filled=0;}
    void check(size_t n){require(written<=spec.logical_bytes && n<=spec.logical_bytes-written,"canonical serializer length changed");}
public:
    merkle_sink(uint64_t bytes,uint64_t chunk,resource_guard &guard):spec{1,1,chunk,bytes},guard(guard){
        require(integrity::valid_specification(spec),"invalid native canonical geometry");
        const uint64_t count=integrity::leaf_count(spec);ticket=shared_workspace().try_acquire(chunk+count*sizeof(digest32)+65536);
        require(bool(ticket),"canonical native stream workspace refused");buffer.resize(size_t(chunk));digests.resize(size_t(count));
    }
    void write(const void *data,size_t bytes)override{check(bytes);const auto *source=static_cast<const unsigned char*>(data);while(bytes){const size_t n=std::min(bytes,buffer.size()-filled);std::memcpy(buffer.data()+filled,source,n);source+=n;bytes-=n;written+=n;filled+=n;if(filled==buffer.size())flush();}}
    void write_tensor(ggml_tensor *tensor,size_t offset,size_t bytes)override{check(bytes);for(size_t done=0;done<bytes;){guard.check(0);const size_t n=std::min(bytes-done,buffer.size()-filled);ggml_backend_tensor_get(tensor,buffer.data()+filled,offset+done,n);done+=n;written+=n;filled+=n;if(filled==buffer.size())flush();}}
    size_t n_bytes()override{return size_t(written);}
    digest32 finish(){require(written==spec.logical_bytes,"canonical native stream incomplete");flush();require(index==digests.size(),"canonical leaf count mismatch");
        integrity::digest_source source;source.count=digests.size();source.user_data=&digests;source.reservation=&ticket;
        source.read=[](void *data,uint64_t at,digest32 &out)noexcept{const auto &v=*static_cast<const std::vector<digest32>*>(data);if(at>=v.size())return false;out=v[size_t(at)];return true;};
        digest32 root;require(integrity::root_from_leaf_digests(spec,source,shared_workspace(),root,resource_guard::abort,&guard)==integrity::status::ok,"canonical native Merkle reduction failed");return root;
    }
};

static std::unique_ptr<llama_model> geometry_model(){
    auto model=std::unique_ptr<llama_model>(llama_model_create(LLM_ARCH_LLAMA,llama_model_default_params()));require(bool(model),"geometry-only model object failed");
    auto &h=model->hparams;h={};h.n_layer_all=layers_count;h.n_embd=kv_heads*head_width;h.n_embd_head_k_full=head_width;h.n_embd_head_v_full=head_width;
    h.n_head_arr.fill(kv_heads);h.n_head_kv_arr.fill(kv_heads);std::iota(h.kv_source_impl.begin(),h.kv_source_impl.end(),0);model->layers.resize(layers_count);return model;
}
static uint64_t tensor_capacity_bytes(){return uint64_t(capacity_cells)*2*layers_count*ggml_row_size(GGML_TYPE_Q8_0,kv_heads*head_width);}
static uint64_t resident_admission_bytes(uint32_t occupied){
    // Actual per-cell vector element types plus the native pinned-STL tree
    // allowance. This is model-state admission, NOT an I/O workspace ticket.
    return tensor_capacity_bytes()+uint64_t(capacity_cells)*(2*sizeof(llama_pos)+sizeof(llama_kv_cell_ext)+sizeof(llama_kv_cells::seq_set_t))+
        (uint64_t(occupied)*2+LLAMA_MAX_SEQ+2)*64+uint64_t((capacity_cells+63)/64)*sizeof(uint64_t)+1024*1024;
}
static std::unique_ptr<llama_kv_cache> make_cache(const llama_model &model,resource_guard &guard,uint32_t occupied){
    guard.check(resident_admission_bytes(occupied));
    return std::make_unique<llama_kv_cache>(model,false,model.hparams,GGML_TYPE_Q8_0,GGML_TYPE_Q8_0,false,false,true,capacity_cells,1,0,LLAMA_SWA_TYPE_NONE,nullptr,nullptr,nullptr,nullptr);
}
static void occupy(llama_kv_cache &cache,uint32_t cells,resource_guard &guard){
    constexpr uint32_t step=64;
    constexpr size_t temporary_bytes=step*(sizeof(llama_token)+sizeof(llama_pos)+sizeof(int32_t)+sizeof(llama_seq_id*)+4*sizeof(uint32_t))+sizeof(llama_ubatch)+sizeof(llama_kv_cache::slot_info)+4096;
    auto ticket=shared_workspace().try_acquire(temporary_bytes);require(bool(ticket),"fixture ubatch metadata budget refused");
    for(uint32_t start=0;start<cells;start+=step){guard.check(0);const uint32_t count=std::min(step,cells-start);llama_seq_id seq=0;
        std::vector<llama_token> tokens(count,1);std::vector<llama_pos> positions(count);std::vector<int32_t> counts(count,1);std::vector<llama_seq_id*> ids(count,&seq);
        std::iota(positions.begin(),positions.end(),llama_pos(start));llama_ubatch batch={};batch.n_tokens=count;batch.n_seq_tokens=count;batch.n_seqs=batch.n_seqs_unq=batch.n_pos=1;
        batch.token=tokens.data();batch.pos=positions.data();batch.n_seq_id=counts.data();batch.seq_id=ids.data();batch.seq_id_unq=&seq;
        const auto slot=cache.find_slot(batch,false);require(!slot.empty(),"native fixture cell allocation failed");cache.apply_ubatch(slot,batch);
    }
    require(cache.seq_pos_min(0)==0 && cache.seq_pos_max(0)==llama_pos(cells-1),"native source cell positions differ");
}
static json tuning(const llama_storage_tuning &t){return {{"mode",t.mode},{"block_bytes",t.block_bytes},{"queue_depth",t.queue_depth},{"bytes_per_second",t.bytes_per_second},{"mean_io_ms",t.mean_io_ms}};}
static json profile_json(const llama_storage_profile &p){return {{"schema",p.schema},{"profile_revision",p.profile_revision},{"volume_id",p.volume_id},{"filesystem",p.filesystem},{"logical_sector_bytes",p.logical_sector_bytes},{"physical_sector_bytes",p.physical_sector_bytes},{"alignment_bytes",p.alignment_bytes},{"read",tuning(p.read)},{"write",tuning(p.write)}};}
static json metrics_json(const stream_metrics &m){
    json result;
#define METRIC_FIELD(name) result[#name]=m.name
    METRIC_FIELD(logical_bytes); METRIC_FIELD(physical_bytes); METRIC_FIELD(read_bytes);
    METRIC_FIELD(written_bytes); METRIC_FIELD(workspace_peak_bytes); METRIC_FIELD(io_mode);
    METRIC_FIELD(io_block_bytes); METRIC_FIELD(io_queue_depth); METRIC_FIELD(total_ms);
    METRIC_FIELD(setup_ms); METRIC_FIELD(read_io_ms); METRIC_FIELD(write_io_ms);
    METRIC_FIELD(hash_cpu_ms); METRIC_FIELD(hash_wait_ms); METRIC_FIELD(flush_ms);
    METRIC_FIELD(verify_ms); METRIC_FIELD(copy_ms); METRIC_FIELD(io_requests);
    METRIC_FIELD(io_peak_outstanding); METRIC_FIELD(guard_checks); METRIC_FIELD(metadata_write_count);
    METRIC_FIELD(normal_io_priority_set_succeeded); METRIC_FIELD(normal_io_priority_error);
    METRIC_FIELD(reserve_extents_attempted); METRIC_FIELD(reserve_extents_succeeded); METRIC_FIELD(reserve_extents_error);
    METRIC_FIELD(reserve_extents_bytes); METRIC_FIELD(reserve_extents_ms);
    METRIC_FIELD(ring_buffer_reuse_count); METRIC_FIELD(metadata_buffered_read_bytes); METRIC_FIELD(metadata_io_mode); METRIC_FIELD(metadata_buffered_reopen_error); METRIC_FIELD(metadata_buffered_succeeded); METRIC_FIELD(metadata_buffered_attempted);
    METRIC_FIELD(presize_file_attempted); METRIC_FIELD(presize_file_succeeded); METRIC_FIELD(presize_file_error);
    METRIC_FIELD(presize_file_bytes); METRIC_FIELD(presize_file_ms);
    METRIC_FIELD(sparse_presize_attempted); METRIC_FIELD(sparse_presize_succeeded); METRIC_FIELD(sparse_presize_error);
    METRIC_FIELD(sparse_presize_ms); METRIC_FIELD(sparse_presize_attributes_valid); METRIC_FIELD(sparse_presize_file_attributes);
    METRIC_FIELD(metadata_table_write_bytes); METRIC_FIELD(metadata_footer_write_bytes); METRIC_FIELD(hash_backpressure_events);
    METRIC_FIELD(hash_notifications_before_wait); METRIC_FIELD(io_mean_outstanding); METRIC_FIELD(io_qd_holes_ms);
    METRIC_FIELD(io_ready_holes_ms); METRIC_FIELD(io_empty_ms); METRIC_FIELD(guard_query_ms);
    METRIC_FIELD(io_submit_api_ms); METRIC_FIELD(io_completion_wait_ms); METRIC_FIELD(chunk_to_submit_mean_ms);
    METRIC_FIELD(chunk_to_submit_max_ms); METRIC_FIELD(hash_completion_mean_ms); METRIC_FIELD(hash_completion_max_ms);
    METRIC_FIELD(producer_wait_ms); METRIC_FIELD(producer_wait_hash_ms); METRIC_FIELD(producer_wait_io_ms);
    METRIC_FIELD(producer_wait_both_ms); METRIC_FIELD(hash_backpressure_wait_ms); METRIC_FIELD(hash_leaf_work_wall_sum_ms);
    METRIC_FIELD(setup_path_pin_ms); METRIC_FIELD(setup_profile_lookup_ms); METRIC_FIELD(setup_pool_metadata_ms);
    METRIC_FIELD(setup_open_validate_ms); METRIC_FIELD(setup_queue_create_ms); METRIC_FIELD(setup_frame_io_ms);
    METRIC_FIELD(setup_table_verify_ms); METRIC_FIELD(setup_worker_start_ms); METRIC_FIELD(authentication_tail_ms);
    METRIC_FIELD(io_submit_mutex_wait_ms); METRIC_FIELD(io_submit_mutex_wait_max_ms); METRIC_FIELD(io_error_mutex_wait_ms);
    METRIC_FIELD(io_error_mutex_wait_max_ms); METRIC_FIELD(io_relock_wait_ms); METRIC_FIELD(io_submission_start_span_ms);
    METRIC_FIELD(io_submit_mutex_acquisitions); METRIC_FIELD(io_error_mutex_acquisitions); METRIC_FIELD(io_sync_failed_requests);
    METRIC_FIELD(io_completion_packets); METRIC_FIELD(io_job_callbacks); METRIC_FIELD(io_cancel_during_submit);
    METRIC_FIELD(io_post_accept_cancelled); METRIC_FIELD(io_peak_submitting); METRIC_FIELD(io_pending_requests);
    METRIC_FIELD(io_submitting_requests); METRIC_FIELD(io_sync_accepted_requests); METRIC_FIELD(io_async_accepted_requests);
    METRIC_FIELD(read_unique_bytes); METRIC_FIELD(read_reread_bytes); METRIC_FIELD(read_at_calls);
    METRIC_FIELD(visit_verified_calls);
#undef METRIC_FIELD
    result["setup_frame_aux_allocate_ms"]=m.setup_frame_aux_allocate_ms;
    result["setup_frame_read_ms"]=m.setup_frame_read_ms;
    result["setup_frame_validate_ms"]=m.setup_frame_validate_ms;
    result["setup_frame_read_guard_ms"]=m.setup_frame_read_guard_ms;
    const auto & d=m.write_submit;
    auto standard=[](const write_file_standard_sample & s){return json{{"queried",s.queried},{"valid",s.valid},{"error",s.error},
        {"allocation_bytes",s.valid?json(s.allocation_bytes):json(nullptr)},{"eof_bytes",s.valid?json(s.eof_bytes):json(nullptr)}};};
    auto records=[](const std::array<write_submit_record,8> & a,uint32_t count){json out=json::array();
        for(size_t i=0;i<std::min<size_t>(count,a.size());++i)out.push_back({{"offset",a[i].offset},{"bytes",a[i].bytes},
            {"wall_ms",a[i].wall_ms},{"pending_before",a[i].pending_before}});return out;};
    result["write_submit_diagnostics"]={{"active",d.active},{"scope","payload WriteFile submissions only; fixed first8/top8; wall not CPU; after-drain excludes table/footer"},
        {"calls",d.calls},{"count_at_least_20ms",d.count_at_least_20ms},{"maximum_ms",d.maximum_ms},
        {"first",records(d.first,d.first_count)},{"top",records(d.top,d.top_count)},
        {"before_first_write",standard(d.before_first_write)},{"after_payload_drain",standard(d.after_payload_drain)},
        {"priorities_queried",d.priorities_queried},{"process_priority_error",d.process_priority_error},{"thread_priority_error",d.thread_priority_error},
        {"process_priority_class",d.process_priority_valid?json(d.process_priority_class):json(nullptr)},
        {"thread_cpu_priority",d.thread_priority_valid?json(d.thread_priority):json(nullptr)}};
    return result;
}

struct file_identity {FILE_ID_INFO id={};uint64_t bytes=0;};
static file_identity identity(HANDLE file,uint64_t expected){FILE_ATTRIBUTE_TAG_INFO attributes={};LARGE_INTEGER bytes={};file_identity out;
    require(GetFileInformationByHandleEx(file,FileAttributeTagInfo,&attributes,sizeof(attributes)) && !(attributes.FileAttributes&(FILE_ATTRIBUTE_DIRECTORY|FILE_ATTRIBUTE_REPARSE_POINT|FILE_ATTRIBUTE_COMPRESSED|FILE_ATTRIBUTE_SPARSE_FILE)) &&
        GetFileInformationByHandleEx(file,FileIdInfo,&out.id,sizeof(out.id)) && GetFileSizeEx(file,&bytes) && uint64_t(bytes.QuadPart)==expected,"fresh native generation identity/size/attributes mismatch");out.bytes=expected;return out;}
static file_identity capture_identity(const fs::path &path,uint64_t bytes){owned_handle file;file.value=CreateFileW(path.c_str(),FILE_READ_ATTRIBUTES,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_FLAG_OPEN_REPARSE_POINT,nullptr);require(file.value!=INVALID_HANDLE_VALUE,"cannot identify fresh fixture generation");return identity(file.value,bytes);}
static void remove_fresh_generation(const fs::path &path,const file_identity &expected){owned_handle file;file.value=CreateFileW(path.c_str(),GENERIC_READ|DELETE,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_FLAG_OPEN_REPARSE_POINT,nullptr);require(file.value!=INVALID_HANDLE_VALUE,"cannot reopen owned closed fixture generation for cleanup");const auto actual=identity(file.value,expected.bytes);
    require(actual.id.VolumeSerialNumber==expected.id.VolumeSerialNumber && std::memcmp(actual.id.FileId.Identifier,expected.id.FileId.Identifier,16)==0,"fixture cleanup refused replaced file identity");FILE_DISPOSITION_INFO dispose={TRUE};require(SetFileInformationByHandle(file.value,FileDispositionInfo,&dispose,sizeof(dispose))!=FALSE,"fixture by-handle cleanup failed");}
static void persist(const fs::path &root,const json &receipt,size_t revision){const auto file=root/("results-"+std::to_string(revision)+".json");require(!fs::exists(file),"fixture result already exists");const auto bytes=receipt.dump(2)+"\n";owned_handle output;output.value=CreateFileW(file.c_str(),GENERIC_WRITE,0,nullptr,CREATE_NEW,FILE_ATTRIBUTE_NORMAL,nullptr);require(output.value!=INVALID_HANDLE_VALUE,"cannot create fixture receipt");DWORD written=0;require(bytes.size()<=MAXDWORD && WriteFile(output.value,bytes.data(),DWORD(bytes.size()),&written,nullptr) && written==bytes.size() && FlushFileBuffers(output.value),"fixture receipt persistence failed");}

int main(int argc,char **argv){
    // No implicit benchmark or multi-GB allocation: owner must explicitly invoke.
    if(argc<7 || std::string(argv[1])!="--execute"){
        std::cout<<"SOURCE-ONLY native CPU memory-state fixture. Explicit: --execute NEW_D_ROOT EXISTING_D_PROFILE_ROOT SHARED_D_Q8_TILE TILE_SHA256 OCCUPIED_CELLS|all [--keep-last] [--chunk-bytes N] [--reserve-extents] [--reuse-ring-buffers] [--presize-file] [--sparse-presize]\n";return argc==1?0:2;
    }
    fs::path root;size_t revision=0;workspace_ticket receipt_ticket;json receipt;
    // Keep pins alive through the catch-path receipt and final owned cleanup.
    std::unique_ptr<directory_pins> parent_pins,root_pins;
    std::unique_ptr<resource_guard> guard_owner;
    try{
        bool warm_restore=false;bool keep_last=false,chunk_override=false,reserve_extents=false,reuse_ring_buffers=false,presize_file=false,sparse_presize=false;uint64_t integrity_chunk_bytes=8ull*1024*1024;
        for(int arg=7;arg<argc;++arg){const std::string option=argv[arg];
            if(option=="--warm-restore"){require(!warm_restore,"duplicate --warm-restore");warm_restore=true;}
            else if(option=="--keep-last"){require(!keep_last,"duplicate --keep-last option");keep_last=true;}
            else if(option=="--reserve-extents"){require(!reserve_extents,"duplicate --reserve-extents option");reserve_extents=true;}
            else if(option=="--reuse-ring-buffers"){require(!reuse_ring_buffers,"duplicate --reuse-ring-buffers option");reuse_ring_buffers=true;}
            else if(option=="--presize-file"){require(!presize_file,"duplicate --presize-file option");presize_file=true;}
            else if(option=="--sparse-presize"){require(!sparse_presize,"duplicate --sparse-presize option");sparse_presize=true;}
            else if(option=="--chunk-bytes"){
                require(!chunk_override && arg+1<argc,"duplicate or missing --chunk-bytes value");const std::string value=argv[++arg];
                require(!value.empty() && std::all_of(value.begin(),value.end(),[](char c){return c>='0' && c<='9';}),"--chunk-bytes requires an unsigned decimal byte count");
                size_t consumed=0;integrity_chunk_bytes=std::stoull(value,&consumed);require(consumed==value.size(),"invalid --chunk-bytes value");chunk_override=true;
            }else throw std::runtime_error("unexpected fixture option");
        }
        require(integrity_chunk_bytes>=integrity::minimum_chunk_bytes && integrity_chunk_bytes<=integrity::maximum_chunk_bytes &&
            !(integrity_chunk_bytes&(integrity_chunk_bytes-1)),"integrity chunk must be a power of two from 64 KiB through 64 MiB");
        root=fs::absolute(fs::u8path(argv[2]));const auto profile_root=fs::absolute(fs::u8path(argv[3]));
        require(root.root_name()==L"D:" && profile_root.root_name()==L"D:" && !fs::exists(root) && fs::is_directory(profile_root),"fresh D fixture/existing D profile root required");
        receipt_ticket=shared_workspace().try_acquire(2*1024*1024);require(bool(receipt_ticket),"fixture receipt workspace refused");
        guard_owner=std::make_unique<resource_guard>();auto &guard=*guard_owner;seed_tile seed(fs::absolute(fs::u8path(argv[4])),argv[5]);
        std::vector<uint32_t> sizes;if(std::string(argv[6])=="all")sizes={16384,163840,491520};else{size_t consumed=0;const auto n=std::stoul(argv[6],&consumed);require(consumed==std::strlen(argv[6]) && (n==16384 || n==163840 || n==491520),"unsupported native fixture occupied count");sizes.push_back(uint32_t(n));}
        require(ggml_blck_size(GGML_TYPE_Q8_0)==32 && ggml_type_size(GGML_TYPE_Q8_0)==34 && ggml_row_size(GGML_TYPE_Q8_0,256)==272,"native Q8 geometry differs");
        ggml_backend_register(ggml_backend_cpu_reg());llama_backend_init();
        for(size_t i=0;i<ggml_backend_dev_count();++i)require(ggml_backend_dev_type(ggml_backend_dev_get(i))==GGML_BACKEND_DEVICE_TYPE_CPU,"non-CPU backend present in native fixture");
        auto model=geometry_model();require(fs::is_directory(root.parent_path()),"fixture immediate parent must already exist");
        parent_pins=std::make_unique<directory_pins>(root.parent_path());require(fs::create_directory(root),"fresh fixture directory creation failed");root_pins=std::make_unique<directory_pins>(root);
        llama_storage_profile selected={};
        // Cached profiles return before the callback; a miss/corrupt/stale
        // profile aborts rather than silently calibrating a different arm.
        const auto profile_status=llama_storage_profile_get(profile_root.u8string().c_str(),false,[](void*){return true;},nullptr,&selected);
        require(profile_status==LLAMA_STORAGE_CACHED,"existing matching cached profile is required; no calibration arm permitted");
        receipt={{"schema",1},{"scope","native_cpu_memory_state_component_not_context_capi_or_model_inference"},{"native_payload_format","llama_kv_cache::state_write(seq_id=0,flags=0); no context/token envelope"},
            {"geometry",{{"capacity_cells",capacity_cells},{"layers",layers_count},{"kv_heads",kv_heads},{"head_width",head_width},{"n_seq_max",1},{"k_type","q8_0"},{"v_type","q8_0"},{"bytes_per_live_cell",6528},{"tensor_capacity_bytes",tensor_capacity_bytes()}}},
            {"data_pattern","incompressible_seeded"},{"data_pattern_sha256",seed.sha256},{"seed_tile_bytes",seed.bytes.size()},{"seed_byte_entropy_bits",seed.byte_entropy_bits},{"tensor_pattern","shared immutable Q8 tile repeated by absolute tensor offset; native metadata/Merkle framing differ from raw fixture; entropy check is not a compression proof"},
            {"native_guards",{{"rss_limit_bytes",native_rss_limit},{"windows_available_floor_bytes",native_available_floor},{"system_commit_floor_bytes",native_commit_floor}}},{"outer_windows_available_floor_bytes",outer_available_floor},
            {"workspace_limit_bytes",workspace_limit_bytes},{"selected_profile",profile_json(selected)},{"source_commit",nullptr},{"binary_sha256",nullptr},{"pins_note","launch harness must attach measured binary/source pins; not inferred here"},
            {"repeats_per_size",3},{"requested_occupied_counts",sizes},{"full_three_size_matrix",sizes.size()==3},{"size_setups",json::array()},{"cases",json::array()},{"completed",false}};
        receipt["clock_scope"]={{"save_total","writer creation through native export, finish/durable flush, canonical root/count validation, publication, writer reset/close"},
            {"restore_total","reader creation through native metadata/tensor prepare, full verification, logical commit, metrics capture, reader reset/drain/close"},
            {"excluded","source construction/seed initialization/canonical prehash, target allocation/zeroing, postcommit exact readback, receipt output/cleanup"}};
        receipt["configured_integrity_chunk_bytes"]=integrity_chunk_bytes;receipt["diagnostic_integrity_chunk_override"]=chunk_override;
        receipt["reserve_extents_diagnostic_requested"]=reserve_extents;
        receipt["presize_file_diagnostic_requested"]=presize_file;
        receipt["warm_restore_requested"]=warm_restore;
        receipt["sparse_presize_diagnostic_requested"]=sparse_presize;
        receipt["sparse_presize_scope"]="opt-in fresh known-size sparse control plus exact EOF inside save clock; unsupported sparse control falls through to ordinary EOF; all bytes still written/hash/flush/published; no VDL/SetZeroData/privileges; matching raw arm required; not default promotion";
        receipt["presize_file_scope"]="opt-in exact known physical FileEndOfFileInfo inside save clock; no VDL/privileges; all writes/hash/flush/publication still required; matched raw arm needed; not default promotion";
        receipt["reuse_ring_buffers_diagnostic_requested"]=reuse_ring_buffers;
        receipt["reuse_ring_buffers_scope"]="opt-in bounded idle ring cache; first allocation inside first operation; cached buffer tickets continuously charged to shared192MiB and subject to pressure trim; no clock changes or outside-clock purge; not default promotion";
        receipt["reserve_extents_scope"]="opt-in known-physical write FileAllocationInfo inside save clock; no EOF/VDL/privilege change; requires matching independent raw arm; not default promotion";
        receipt["integrity_chunk_scope"]="diagnostic I/O framing only; default 8 MiB remains unchanged; no KV/model preset or policy adoption";
        receipt["metric_notes"]={{"setup_stages","once-per-constructor wall intervals; disjoint named stages omit minor bookkeeping and need not sum to setup_ms"},
            {"authentication_tail_ms","reader-only nonnegative gap from last payload completion-packet processing to final successful leaf authentication; null until available"},
            {"worker_wall_sums","parallel hash wall sums overlap other stages; not CPU time and not additive critical-path durations"},
            {"unavailable_values","NaN metrics serialize as null; no substitute positive timing is invented"}};
        persist(root,receipt,++revision);
        for(size_t size_index=0;size_index<sizes.size();++size_index){const auto occupied=sizes[size_index];require(capacity_cells%256==0 && occupied%256==0,"native fixture cell alignment differs");guard.check(0);
            receipt["active_occupied_cells"]=occupied;receipt["active_repeat"]=nullptr;persist(root,receipt,++revision);
            json size_setup={{"size_band",occupied==16384?"~100MiB":occupied==163840?"~1GiB":">=3GB"},{"occupied_cells",occupied},{"capacity_cells",capacity_cells},{"tensor_payload_bytes",uint64_t(occupied)*6528},{"source_memory_before",memory_json(sample_memory())}};
            auto source=make_cache(*model,guard,occupied);occupy(*source,occupied,guard);
            {tile_sweep initialize(seed,guard,true);source->state_write(initialize,0);require(initialize.tensor_bytes==uint64_t(occupied)*6528 && initialize.tensor_ranges==2*layers_count,"actual native source tensor payload differs from geometry");}
            counted_sink sizing;source->state_write(sizing,0);const uint64_t logical=sizing.n_bytes();require(logical>=uint64_t(occupied)*6528 && logical<uint64_t(occupied)*6528+64ull*1024*1024,"native serialized size outside explicit band");
            const auto oracle_start=clock_type::now();digest32 expected_root;{merkle_sink oracle(logical,integrity_chunk_bytes,guard);source->state_write(oracle,0);expected_root=oracle.finish();}size_setup["canonical_prehash_ms_untimed"]=milliseconds(oracle_start);
            size_setup["canonical_integrity_chunk_bytes"]=integrity_chunk_bytes;
            size_setup["logical_bytes"]=logical;size_setup["canonical_merkle_root_hex"]=hex(expected_root);size_setup["source_initializations"]=1;size_setup["canonical_prehash_count"]=1;
            receipt["size_setups"].push_back(size_setup);uint64_t stable_physical_bytes=0;
            for(unsigned repeat=0;repeat<3;++repeat){
            require(bool(source),"repeat source was not preserved from verified restore");guard.check(0);
            receipt["active_repeat"]=repeat+1;persist(root,receipt,++revision);
            json row={{"size_band",size_setup["size_band"]},{"occupied_cells",occupied},{"capacity_cells",capacity_cells},{"tensor_payload_bytes",uint64_t(occupied)*6528},
                {"repeat",repeat+1},{"size_setup_index",size_index},{"source_origin",repeat==0?"initialized_once_for_size":"previous_repeat_verified_restored_target"},{"source_memory_before",memory_json(sample_memory())}};
            const auto stem=std::to_string(occupied)+"-repeat-"+std::to_string(repeat+1);
            const auto destination=root/(stem+".bin"),temporary=root/(stem+".new");
            stream_options options;options.cache_root=root.u8string();options.logical_bytes=logical;options.maximum_logical_bytes=logical;options.abort=resource_guard::abort;options.abort_data=&guard;
            options.integrity_chunk_bytes=integrity_chunk_bytes;
            options.reserve_extents=reserve_extents;
            options.reuse_ring_buffers=reuse_ring_buffers;
            options.presize_file=presize_file;
            options.sparse_presize=sparse_presize;
            // The existing profile is cached per-volume; generation ownership
            // stays inside this fresh fixture namespace, never the shared root.
            const auto save_start=clock_type::now();auto writer=stream_writer::create(temporary.u8string(),options);
            llama_storage_export_stats exported;const auto producer_start=clock_type::now();
            {llama_io_write_storage sink(*writer);source->state_write(sink,0);sink.finish_metadata();require(sink.n_bytes()==logical,"timed native serializer count changed");exported=sink.export_stats();}
            const double producer_ms=milliseconds(producer_start);
            const auto finish_start=clock_type::now();const auto written=writer->finish();const double writer_finish_ms=milliseconds(finish_start);const auto save_verify_start=clock_type::now();
            require(written.logical_bytes==logical && written.chunk_bytes==integrity_chunk_bytes && integrity::constant_time_equal(written.root,expected_root),"timed native save root/count/chunk differs from canonical prehash");
            if(repeat==0)stable_physical_bytes=written.physical_bytes;
            require(written.physical_bytes==stable_physical_bytes,"physical frame length changed between matched repeats");
            require(written.metrics.profile.profile_revision==selected.profile_revision && std::strcmp(written.metrics.profile.volume_id,selected.volume_id)==0 &&
                written.metrics.profile.write.mode==selected.write.mode && written.metrics.profile.write.block_bytes==selected.write.block_bytes && written.metrics.profile.write.queue_depth==selected.write.queue_depth,"native write profile changed from matched arm");
            row["save_verify_ms"]=milliseconds(save_verify_start);const auto publication=clock_type::now();writer->publish_as(destination.u8string());row["publish_ms"]=milliseconds(publication);
            const auto writer_release_start=clock_type::now();writer.reset();const double writer_release_ms=milliseconds(writer_release_start);row["save_total_ms"]=milliseconds(save_start);
            row["writer_finish_ms"]=writer_finish_ms;row["writer_release_ms"]=writer_release_ms;
            row["producer_wall_ms"]=producer_ms;row["export"]={{"host_bytes",exported.host_bytes},{"host_ms",exported.host_ms},{"device_bytes",exported.device_bytes},{"device_ms",exported.device_ms},{"unknown_bytes",exported.unknown_bytes},{"unknown_ms",exported.unknown_ms}};
            const auto owned_identity=capture_identity(destination,written.physical_bytes);
            row["logical_bytes"]=logical;row["physical_bytes"]=written.physical_bytes;row["alignment_bytes"]=written.alignment_bytes;row["chunk_bytes"]=written.chunk_bytes;row["leaf_count"]=written.leaf_count;
            row["canonical_merkle_root_hex"]=hex(expected_root);row["written_merkle_root_hex"]=hex(written.root);row["profile"]=profile_json(written.metrics.profile);row["save"]=metrics_json(written.metrics);
            source.reset(); // No tensor-capturing observer/callback survives this line.
            row["source_released_before_target"]=true;row["memory_before_target"]=memory_json(sample_memory());guard.check(resident_admission_bytes(occupied));
            std::unique_ptr<llama_kv_cache> target;
            auto restore_once = [&](json & out_row) {
                guard.check(resident_admission_bytes(occupied));
            const auto allocation=clock_type::now();target=make_cache(*model,guard,occupied);out_row["target_allocation_ms_excluded"]=milliseconds(allocation);
            // Freed source addresses may be reused by the CPU allocator. Clear
            // target bytes so a missing copy cannot pass through stale seed data.
            const auto clear_target=clock_type::now();guard.check(0);target->clear(true);out_row["target_zero_initialization_ms_excluded"]=milliseconds(clear_target);
            require(target->state_restore_can_write_empty(),"target lacks exclusive globally empty physical destinations");
            const auto restore_start=clock_type::now();std::shared_ptr<stream_reader> reader=stream_reader::open(destination.u8string(),written,options);
            double prepare_ms=0,commit_ms=0,verify_ms=0;llama_storage_restore_stats parse_stats;
            {llama_io_read_storage input(reader,destination.u8string(),true);const auto prepare=clock_type::now();target->state_read(input,0);prepare_ms=milliseconds(prepare);
                require(input.n_bytes()==logical && target->seq_pos_max(0)<0 && target->get_cells(uint32_t(0)).get_used()==0,"native prepare published metadata early or consumed wrong bytes");
                const auto verify=clock_type::now();input.prepare_publication();verify_ms=milliseconds(verify);parse_stats=input.measured(prepare_ms);
                const auto commit=clock_type::now();input.commit();commit_ms=milliseconds(commit);
            }
            const auto read_metrics=reader->metrics();const auto reader_release_start=clock_type::now();reader.reset();const double reader_release_ms=milliseconds(reader_release_start);out_row["restore_total_ms"]=milliseconds(restore_start);
            out_row["reader_release_ms"]=reader_release_ms;
            out_row["prepare_ms"]=prepare_ms;out_row["deserialize_ms"]=parse_stats.deserialize_ms;out_row["source_access_ms"]=parse_stats.source_access_ms;out_row["tensor_copy_ms"]=parse_stats.tensor_copy_ms;out_row["tensor_copy_bytes"]=parse_stats.tensor_copy_bytes;
            require(read_metrics.profile.profile_revision==selected.profile_revision && std::strcmp(read_metrics.profile.volume_id,selected.volume_id)==0 &&
                read_metrics.io_mode==selected.read.mode && read_metrics.io_block_bytes==selected.read.block_bytes && read_metrics.io_queue_depth==selected.read.queue_depth,"native read profile changed from matched arm");
            out_row["restore_verify_ms"]=verify_ms;out_row["logical_commit_ms"]=commit_ms;out_row["restore"]=metrics_json(read_metrics);
            require(target->seq_pos_min(0)==0 && target->seq_pos_max(0)==llama_pos(occupied-1) && target->get_cells(uint32_t(0)).get_used()==occupied,"native committed cell metadata differs");
            const auto readback=clock_type::now();{tile_sweep verify(seed,guard,false);target->state_write(verify,0);require(verify.tensor_bytes==uint64_t(occupied)*6528,"native tensor readback count differs");}
            {merkle_sink oracle(logical,integrity_chunk_bytes,guard);target->state_write(oracle,0);require(integrity::constant_time_equal(oracle.finish(),expected_root),"committed native serialized metadata/tensor root differs");}
            out_row["postcommit_exact_readback_ms_excluded"]=milliseconds(readback);
                out_row["restore_MBps"]=double(written.physical_bytes)/1000/out_row["restore_total_ms"].get<double>();
            };
            restore_once(row);
            if(warm_restore){
                target.reset();
                const auto same=capture_identity(destination,written.physical_bytes);
                require(same.id.VolumeSerialNumber==owned_identity.id.VolumeSerialNumber &&
                    std::memcmp(same.id.FileId.Identifier,owned_identity.id.FileId.Identifier,16)==0,"warm restore generation identity changed");
                json warm;restore_once(warm);warm["same_generation_verified"]=true;
                row["warm_restore"]=std::move(warm);
            }
            // Reuse the actual verified restored state, not a regenerated input.
            // The old source is already destroyed above, so two caches never coexist.
            if(repeat+1<3)source=std::move(target);else target.reset();
            row["save_MBps"]=double(written.physical_bytes)/1000/row["save_total_ms"].get<double>();row["restore_MBps"]=double(written.physical_bytes)/1000/row["restore_total_ms"].get<double>();
            row["passed"]=true;row["resource_guard_cumulative"]=guard.snapshot();row["payload_retained"]=keep_last && repeat+1==3 && size_index+1==sizes.size();row["payload_file"]=destination.u8string();receipt["cases"].push_back(row);
            // Durably preserve metrics/hash checks BEFORE removing owned data.
            persist(root,receipt,++revision);
            if(!row["payload_retained"].get<bool>())remove_fresh_generation(destination,owned_identity);
            receipt["cases"].back()["payload_removed_after_verified_receipt"]=!row["payload_retained"].get<bool>();persist(root,receipt,++revision);
            std::cout<<"PASS native_cpu_memory_state occupied="<<occupied<<" repeat="<<repeat+1<<" logical="<<logical<<" physical="<<written.physical_bytes<<" no_model_inference=true\n"<<std::flush;
            }
        }
        receipt["completed"]=true;receipt["active_occupied_cells"]=nullptr;receipt["active_repeat"]=nullptr;receipt["resource_guard_cumulative"]=guard.snapshot();receipt["workspace_peak_bytes"]=shared_workspace().snapshot().peak_reserved_bytes;persist(root,receipt,++revision);model.reset();llama_backend_free();return 0;
    }catch(const std::exception &error){std::cerr<<"FAIL native CPU memory-state fixture: "<<error.what()<<"\n";try{if(!root.empty() && fs::is_directory(root) && !receipt.is_null()){receipt["completed"]=false;receipt["error"]=error.what();if(guard_owner)receipt["resource_guard_cumulative"]=guard_owner->snapshot();persist(root,receipt,++revision);}}catch(...){}return 1;}
}
