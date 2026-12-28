// Guarded engine component diagnostic. Not a model/native-KV acceptance test.
#include "llama-storage-stream.h"
#define NOMINMAX
#include <windows.h>
#include <bcrypt.h>
#include "nlohmann/json.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>
using namespace llama_storage;namespace fs=std::filesystem;using json=nlohmann::json;
using timer=std::chrono::steady_clock;
static double elapsed(timer::time_point start){return std::chrono::duration<double,std::milli>(timer::now()-start).count();}
static std::string hex(const digest32&d){const char x[]="0123456789abcdef";std::string out;for(auto b:d){out+=x[b>>4];out+=x[b&15];}return out;}
static json metrics(const stream_metrics&m){json out={{"logical_bytes",m.logical_bytes},{"physical_bytes",m.physical_bytes},{"read_bytes",m.read_bytes},{"written_bytes",m.written_bytes},{"workspace_peak_bytes",m.workspace_peak_bytes},{"io_mode",m.io_mode},{"io_block_bytes",m.io_block_bytes},{"io_queue_depth",m.io_queue_depth},{"total_ms",m.total_ms},{"setup_ms",m.setup_ms},{"read_io_ms",m.read_io_ms},{"write_io_ms",m.write_io_ms},{"hash_cpu_ms",m.hash_cpu_ms},{"hash_wait_ms",m.hash_wait_ms},{"flush_ms",m.flush_ms},{"verify_ms",m.verify_ms},{"copy_ms",m.copy_ms}};
#define TRACE_FIELD(name) out[#name]=m.name
    TRACE_FIELD(io_requests);TRACE_FIELD(io_peak_outstanding);TRACE_FIELD(guard_checks);TRACE_FIELD(metadata_write_count);TRACE_FIELD(metadata_table_write_bytes);TRACE_FIELD(metadata_footer_write_bytes);
    TRACE_FIELD(hash_backpressure_events);TRACE_FIELD(hash_notifications_before_wait);TRACE_FIELD(io_mean_outstanding);TRACE_FIELD(io_qd_holes_ms);TRACE_FIELD(io_ready_holes_ms);TRACE_FIELD(io_empty_ms);TRACE_FIELD(guard_query_ms);TRACE_FIELD(io_submit_api_ms);TRACE_FIELD(io_completion_wait_ms);
    TRACE_FIELD(chunk_to_submit_mean_ms);TRACE_FIELD(chunk_to_submit_max_ms);TRACE_FIELD(hash_completion_mean_ms);TRACE_FIELD(hash_completion_max_ms);TRACE_FIELD(producer_wait_ms);TRACE_FIELD(producer_wait_hash_ms);TRACE_FIELD(producer_wait_io_ms);TRACE_FIELD(producer_wait_both_ms);TRACE_FIELD(hash_backpressure_wait_ms);
    TRACE_FIELD(hash_leaf_work_wall_sum_ms);TRACE_FIELD(io_submit_mutex_wait_ms);TRACE_FIELD(io_submit_mutex_wait_max_ms);TRACE_FIELD(io_error_mutex_wait_ms);TRACE_FIELD(io_error_mutex_wait_max_ms);TRACE_FIELD(io_submit_mutex_acquisitions);TRACE_FIELD(io_error_mutex_acquisitions);TRACE_FIELD(io_relock_wait_ms);TRACE_FIELD(io_submission_start_span_ms);
    TRACE_FIELD(io_sync_failed_requests);TRACE_FIELD(io_completion_packets);TRACE_FIELD(io_job_callbacks);TRACE_FIELD(io_cancel_during_submit);TRACE_FIELD(io_post_accept_cancelled);TRACE_FIELD(io_peak_submitting);TRACE_FIELD(read_unique_bytes);TRACE_FIELD(read_reread_bytes);TRACE_FIELD(read_at_calls);TRACE_FIELD(visit_verified_calls);
    TRACE_FIELD(io_pending_requests);TRACE_FIELD(io_submitting_requests);TRACE_FIELD(io_sync_accepted_requests);TRACE_FIELD(io_async_accepted_requests);
    // Phase3 bench-only decomposition (storage-investigation): expose constructor sub-stages and finish tail already measured in stream_metrics.
    TRACE_FIELD(setup_path_pin_ms);TRACE_FIELD(setup_profile_lookup_ms);TRACE_FIELD(setup_pool_metadata_ms);TRACE_FIELD(setup_open_validate_ms);TRACE_FIELD(setup_queue_create_ms);TRACE_FIELD(setup_worker_start_ms);TRACE_FIELD(setup_frame_io_ms);
#undef TRACE_FIELD
    return out;}
int main(int argc,char**argv){json receipt={{"schema",1},{"scope","CPU RAM-to-storage engine component diagnostic; not native snapshot/GPU or95percent acceptance"},{"cases",json::array()}};fs::path root;
    try{
        if(argc<2 || argc>6)throw std::runtime_error("D fixture root, optional existing profile root/chunk bytes/source seed/logical bytes required");const bool trace_pair=argc>=3;
        const uint64_t integrity_chunk=argc>=4?std::stoull(argv[3]):8ull*1024*1024;
        if(integrity_chunk!=4ull*1024*1024 && integrity_chunk!=8ull*1024*1024)throw std::runtime_error("Diagnostic chunk must be4MiB or8MiB");
        const uint64_t diagnostic_bytes=argc==6?std::stoull(argv[5]):100ull*1024*1024;
        if(diagnostic_bytes<1024*1024 || diagnostic_bytes>4ull*1024*1024*1024)throw std::runtime_error("Bounded diagnostic bytes required (<=4GiB; allows the gate's 3GiB large trace-pair repeat)");
        root=fs::absolute(fs::u8path(argv[1]));if(root.root_name()!=L"D:" || fs::exists(root))throw std::runtime_error("fresh D fixture required");fs::create_directories(root);
        constexpr size_t seed_bytes=16*1024*1024,copy_bytes=8*1024*1024;
        auto seed_ticket=shared_workspace().try_acquire(seed_bytes),copy_ticket=shared_workspace().try_acquire(copy_bytes);if(!seed_ticket || !copy_ticket)throw std::runtime_error("diagnostic producer budget refused");
        std::vector<unsigned char>seed(seed_bytes),copy(copy_bytes);
        const auto prepare=timer::now();
        if(argc>=5){const auto source=fs::absolute(fs::u8path(argv[4]));if(source.root_name()!=L"D:" || fs::file_size(source)!=seed.size())throw std::runtime_error("D16MiB diagnostic source seed required");std::ifstream input(source,std::ios::binary);if(!input.read(reinterpret_cast<char*>(seed.data()),seed.size()))throw std::runtime_error("source seed read failed");receipt["source_seed_input"]=source.u8string();}
        else if(BCryptGenRandom(nullptr,seed.data(),ULONG(seed.size()),BCRYPT_USE_SYSTEM_PREFERRED_RNG)<0)throw std::runtime_error("source initialization failed");
        {HANDLE out=CreateFileW((root/"producer-seed.bin").c_str(),GENERIC_WRITE,0,nullptr,CREATE_NEW,FILE_ATTRIBUTE_NORMAL,nullptr);DWORD n=0;
            const bool ok=out!=INVALID_HANDLE_VALUE && WriteFile(out,seed.data(),DWORD(seed.size()),&n,nullptr) && n==seed.size() && FlushFileBuffers(out);
            if(out!=INVALID_HANDLE_VALUE)CloseHandle(out);if(!ok)throw std::runtime_error("source seed evidence write failed");}
        receipt["source_preparation_ms"]=elapsed(prepare);receipt["producer_seed_bytes"]=seed_bytes;
        // Volume preparation is an independently recorded first-use operation;
        // every transfer below still includes engine/provider/thread setup.
        llama_storage_profile profile={};const auto calibration=timer::now();const auto status=llama_storage_profile_get(trace_pair?argv[2]:root.u8string().c_str(),false,nullptr,nullptr,&profile);
        receipt["volume_profile_setup_ms"]=elapsed(calibration);receipt["volume_profile_status"]=status;receipt["volume_identity"]=profile.volume_id;
        receipt["profile_schema"]=profile.schema;receipt["profile_revision"]=profile.profile_revision;receipt["profile_calibrated_unix_seconds"]=profile.calibrated_unix_seconds;
        receipt["protocol"]=trace_pair?"One configured-size save then two immediate same-process unbuffered restores; explicit integrity chunk/final flush unchanged":"Three-size initial diagnostic";receipt["pairing_scope"]="Within one invocation the second restore reuses that invocation's save (save_reused_for_pair=true on restore_index=1). A strict gate pairing must use a FRESH invocation (fresh save) per repeat and must not pair one invocation's save against multiple raw repeats.";
        receipt["configured_integrity_chunk_bytes"]=integrity_chunk;
        const std::vector<uint64_t>sizes=trace_pair?std::vector<uint64_t>{diagnostic_bytes}:std::vector<uint64_t>{100ull*1024*1024,1024ull*1024*1024,3ull*1024*1024*1024};
        for(uint64_t bytes:sizes){
            const auto name=std::to_string(bytes);const auto temporary=root/(name+".new"),destination=root/(name+".bin");
            stream_options options;options.cache_root=root.u8string();options.logical_bytes=bytes;options.maximum_logical_bytes=bytes;
            options.integrity_chunk_bytes=integrity_chunk;
            const auto start=timer::now();auto writer=stream_writer::create(temporary.u8string(),options);const auto create_ms=elapsed(start);
            const auto producer_start=timer::now();
            for(uint64_t offset=0;offset<bytes;){const size_t n=size_t(std::min<uint64_t>(seed.size(),bytes-offset));writer->append(seed.data(),n);offset+=n;}
            const auto producer_ms=elapsed(producer_start);const auto finish_start=timer::now();
            const auto written=writer->finish();const auto finish_ms=elapsed(finish_start);const auto publication=timer::now();writer->publish_as(destination.u8string());const auto publish_ms=elapsed(publication);const auto save_ms=elapsed(start);writer.reset();
            for(unsigned restore_index=0;restore_index<(trace_pair?2u:1u);++restore_index){
            const auto restore_start=timer::now();auto reader=stream_reader::open(destination.u8string(),written,options);uint64_t compared=0;
            reader->visit_verified(0,bytes,[&](uint64_t offset,const unsigned char*data,size_t count){
                while(count){const size_t at=size_t(offset%seed.size()),n=std::min({count,seed.size()-at,copy.size()});std::memcpy(copy.data(),data,n);if(std::memcmp(copy.data(),seed.data()+at,n))throw std::runtime_error("verified diagnostic data mismatch");offset+=n;data+=n;count-=n;compared+=n;}
            });const auto read=reader->verify_all();const auto restore_ms=elapsed(restore_start);reader.reset();
            receipt["cases"].push_back({{"logical_bytes",bytes},{"actual_framed_bytes",written.physical_bytes},{"alignment_bytes",written.alignment_bytes},{"chunk_bytes",written.chunk_bytes},{"leaf_count",written.leaf_count},{"root",hex(written.root)},{"file",destination.u8string()},{"save_total_ms",save_ms},{"create_ms",create_ms},{"producer_ms",producer_ms},{"finish_ms",finish_ms},{"publish_ms",publish_ms},{"restore_total_ms",restore_ms},{"save_MBps",double(written.physical_bytes)/1000/save_ms},{"restore_MBps",double(written.physical_bytes)/1000/restore_ms},{"save",metrics(written.metrics)},{"restore",metrics(read)},{"compared_bytes",compared},{"single_payload_read",read.read_bytes==written.physical_bytes},{"passed_integrity",compared==bytes}});
            receipt["cases"].back()["restore_index"]=restore_index;receipt["cases"].back()["save_reused_for_pair"]=restore_index!=0;
            {std::ofstream out(root/"results.json",std::ios::binary|std::ios::trunc);out<<receipt.dump(2)<<'\n';}
            std::cout<<"storage throughput logical="<<bytes<<" physical="<<written.physical_bytes<<" save_MBps="<<double(written.physical_bytes)/1000/save_ms<<" restore_MBps="<<double(written.physical_bytes)/1000/restore_ms<<" compared="<<compared<<"\n"<<std::flush;
            }
        }
        receipt["completed"]=true;receipt["workspace_peak_bytes"]=shared_workspace().snapshot().peak_reserved_bytes;
        {std::ofstream out(root/"results.json",std::ios::binary|std::ios::trunc);out<<receipt.dump(2)<<'\n';}return 0;
    }catch(const std::exception&e){receipt["completed"]=false;receipt["error"]=e.what();if(!root.empty() && fs::is_directory(root)){std::ofstream out(root/"results.json",std::ios::binary|std::ios::trunc);out<<receipt.dump(2)<<'\n';}std::cerr<<e.what()<<'\n';return 1;}
}
