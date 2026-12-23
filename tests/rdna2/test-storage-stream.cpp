#include "llama-storage-stream.h"
#include "llama-storage-status.h"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <thread>
#include <future>
#include <cstring>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>
namespace fs=std::filesystem;
using namespace llama_storage;
static unsigned checks=0;
#define CHECK(x)do{++checks;if(!(x))throw std::runtime_error(std::to_string(__LINE__)+": " #x);}while(false)
template<class F>static void rejects(F f){bool failed=false;try{f();}catch(const std::exception&){failed=true;}CHECK(failed);}
static unsigned char pattern(uint64_t offset){return (unsigned char)((offset*0x9e3779b97f4a7c15ull)>>(offset%31));}
static void setup_metrics(const stream_metrics&m){double sum=0;for(double value:{m.setup_path_pin_ms,m.setup_profile_lookup_ms,m.setup_pool_metadata_ms,m.setup_open_validate_ms,m.setup_queue_create_ms,m.setup_frame_io_ms,m.setup_table_verify_ms,m.setup_worker_start_ms}){CHECK(std::isfinite(value) && value>=0);sum+=value;}CHECK(sum<=m.setup_ms+0.01);}
static stream_result save(const fs::path&root,const fs::path&target,uint64_t bytes,bool unknown,bool reserve=false,bool presize=false,bool sparse=false,uint64_t chunk_bytes=0){
    stream_options o;o.cache_root=root.u8string();o.logical_bytes=unknown?unknown_logical_bytes:bytes;o.maximum_logical_bytes=bytes;o.reserve_extents=reserve;o.presize_file=presize;o.sparse_presize=sparse;if(chunk_bytes)o.integrity_chunk_bytes=chunk_bytes;
    auto w=stream_writer::create((target.u8string()+".new"),o);uint64_t done=0;
    if(bytes){auto empty=w->acquire_buffer();CHECK(empty.capacity>0);w->commit_buffer(0);}
    // Exercise tiny metadata appends followed by direct producer filling and
    // partial commits within the same boundary leaf.
    unsigned char first[13];for(unsigned i=0;i<sizeof(first);++i)first[i]=pattern(i);
    if(bytes>=sizeof(first)){w->append(first,sizeof(first));done=sizeof(first);}
    while(done<bytes){auto block=w->acquire_buffer();const size_t n=size_t(std::min<uint64_t>(block.capacity,bytes-done));CHECK(n>0);for(size_t i=0;i<n;++i)block.data[i]=pattern(done+i);w->commit_buffer(n);done+=n;}
    const auto result=w->finish();CHECK(result.logical_bytes==bytes);CHECK(result.physical_bytes<=stream_physical_size_bound(bytes,o));
    setup_metrics(result.metrics);CHECK(std::isnan(result.metrics.authentication_tail_ms));
    CHECK(result.metrics.normal_io_priority_set_succeeded && result.metrics.normal_io_priority_error==0);
    CHECK(!bytes || result.metrics.hash_leaf_work_wall_sum_ms>0);CHECK(result.metrics.io_completion_packets==result.metrics.io_requests);CHECK(result.metrics.io_job_callbacks==result.leaf_count);
    CHECK(result.metrics.io_pending_requests==0 && result.metrics.io_submitting_requests==0);CHECK(result.metrics.io_sync_accepted_requests+result.metrics.io_async_accepted_requests==result.metrics.io_requests);
    w->publish_as(target.u8string());w.reset();CHECK(fs::file_size(target)==result.physical_bytes);return result;
}
static void flip(const fs::path&p,uint64_t at){std::fstream f(p,std::ios::in|std::ios::out|std::ios::binary);f.seekg(std::streamoff(at));char c=0;f.read(&c,1);CHECK(bool(f));c^=1;f.seekp(std::streamoff(at));f.write(&c,1);f.flush();CHECK(bool(f));}
static bool stop(void*arg){return static_cast<std::atomic<bool>*>(arg)->load();}
#ifdef _WIN32
struct staging_pin_mock {
    bool accept=false,drained=false,bad_range=false,early_unregister=false;
    void *data=nullptr;size_t bytes=0;unsigned registrations=0,unregistrations=0;
};
static staging_pin_mock * active_staging_pin_mock=nullptr;
static bool mock_register_staging(void *data,size_t bytes){
    auto &mock=*active_staging_pin_mock;++mock.registrations;
    if(!data || !bytes || bytes>64ull*1024*1024)mock.bad_range=true;
    mock.data=data;mock.bytes=bytes;return mock.accept;
}
static void mock_unregister_staging(void *data){
    auto &mock=*active_staging_pin_mock;++mock.unregistrations;
    if(data!=mock.data)mock.bad_range=true;
    if(!mock.drained)mock.early_unregister=true;
}
#endif
static void ring_reuse_cases(const fs::path & root){
    auto & workspace=shared_workspace();
    const auto baseline=workspace.snapshot().reserved_bytes;
    const uint64_t chunk_bytes=65536,logical=7*chunk_bytes+97;
    stream_options o;o.cache_root=root.u8string();o.logical_bytes=o.maximum_logical_bytes=logical;
    o.integrity_chunk_bytes=chunk_bytes;o.reuse_ring_buffers=true;
    auto write_pattern=[&](const fs::path & path,unsigned char salt,bool reused){
        auto writer=stream_writer::create(path.u8string()+".new",o);uint64_t done=0;
        while(done<logical){auto buffer=writer->acquire_buffer();const size_t n=size_t(std::min<uint64_t>(buffer.capacity,logical-done));
            for(size_t i=0;i<n;++i)buffer.data[i]=pattern(done+i)^salt;
            writer->commit_buffer(n);done+=n;}
        auto result=writer->finish();CHECK(result.metrics.ring_buffer_reuse_count==(reused?1:0));
        CHECK(result.metrics.io_requests==result.metrics.io_completion_packets);
        writer->publish_as(path.u8string());writer.reset();return result;
    };
    auto read_pattern=[&](const fs::path & path,const stream_result & result,unsigned char salt){
        auto reader=stream_reader::open(path.u8string(),result,o);uint64_t copied=0;
        reader->visit_verified(0,logical,[&](uint64_t at,const unsigned char * data,size_t n){
            CHECK(at==copied);for(size_t i=0;i<n;++i)CHECK(data[i]==(pattern(at+i)^salt));copied+=n;});
        reader->verify_all();reader->cancel_and_drain();const auto m=reader->metrics();
        CHECK(copied==logical && m.ring_buffer_reuse_count==1);CHECK(m.read_bytes==result.physical_bytes);
        CHECK(m.io_requests==m.io_completion_packets && !m.io_pending_requests && !m.io_submitting_requests);
        reader.reset();
        // Inspect only physical sector padding, which is outside logical hash.
        auto scratch=workspace.try_acquire(128*1024);CHECK(bool(scratch));
        std::ifstream file(path,std::ios::binary);CHECK(bool(file));file.seekg(std::streamoff(logical));
        const size_t padding=size_t((logical+result.alignment_bytes-1)/result.alignment_bytes*result.alignment_bytes-logical);
        std::vector<unsigned char> bytes(padding,0xff);file.read(reinterpret_cast<char*>(bytes.data()),std::streamsize(bytes.size()));CHECK(bool(file));
        CHECK(std::all_of(bytes.begin(),bytes.end(),[](unsigned char b){return b==0;}));
    };
    const auto first=root/"reuse-first.bin",second=root/"reuse-second.bin";
    const auto a=write_pattern(first,0x35,false);CHECK(workspace.snapshot().reserved_bytes==baseline+8*chunk_bytes);
    read_pattern(first,a,0x35);
    const auto b=write_pattern(second,0xca,true);CHECK(a.root!=b.root);CHECK(a.physical_bytes==b.physical_bytes);
    read_pattern(second,b,0xca);
    for(uint64_t at:{logical-1,logical}){flip(second,at);bool delivered=false;
        rejects([&]{auto reader=stream_reader::open(second.u8string(),b,o);
            reader->visit_verified(logical-97,97,[&](uint64_t,const unsigned char*,size_t){delivered=true;});});
        CHECK(!delivered);flip(second,at);}
    {
        const auto temporary=root/"reuse-cancel.new";
        auto cancel_options=o;cancel_options.logical_bytes=unknown_logical_bytes;
        auto writer=stream_writer::create(temporary.u8string(),cancel_options);auto buffer=writer->acquire_buffer();
        std::memset(buffer.data,0xa7,buffer.capacity);test_cancel_next_accepted_submission();writer->commit_buffer(buffer.capacity);
        rejects([&]{writer->finish();});writer->cancel_and_drain();writer.reset();CHECK(!fs::exists(temporary));
    }
    const auto third=root/"reuse-after-cancel.bin";const auto c=write_pattern(third,0x91,true);read_pattern(third,c,0x91);
    CHECK(workspace.snapshot().reserved_bytes==baseline+8*chunk_bytes);
    // This exact real global reservation can succeed only after idle reuse
    // memory is released. No buffers are allocated by the pressure ticket.
    {auto pressure=workspace.try_acquire(workspace_limit_bytes-baseline);CHECK(bool(pressure));
        CHECK(workspace.snapshot().reserved_bytes==workspace_limit_bytes);
        // Without a request scope the same reservation fails immediately.
        CHECK(!workspace.try_acquire(1024*1024));
        // A request scope waits for the holder to drain instead of failing.
        auto release=std::async(std::launch::async,[ticket=std::move(pressure)]() mutable {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));ticket.reset();});
        {workspace_wait_scope wait(std::chrono::milliseconds(5000));
            auto admitted=workspace.try_acquire(1024*1024);CHECK(bool(admitted));}
        release.get();}
    CHECK(workspace.snapshot().reserved_bytes==baseline);
    // Nested scopes restore the enclosing deadline and the outer state.
    {workspace_wait_scope outer(std::chrono::milliseconds(5000));
        {workspace_wait_scope inner(std::chrono::milliseconds(10));}
        auto pressure=workspace.try_acquire(workspace_limit_bytes-baseline);CHECK(bool(pressure));
        auto release=std::async(std::launch::async,[ticket=std::move(pressure)]() mutable {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));ticket.reset();});
        auto admitted=workspace.try_acquire(1024*1024);CHECK(bool(admitted));
        release.get();}
    CHECK(workspace.snapshot().reserved_bytes==baseline);
}
struct trace_probe {
    std::atomic<uint64_t> counts[5]{}, bytes[5]{};
    std::atomic<bool> invalid{false};
    static void collect(void *user,uint32_t stage,uint64_t,uint64_t,uint64_t size,uint64_t begin,uint64_t end) noexcept {
        auto &p=*static_cast<trace_probe*>(user);
        if(stage<1 || stage>4 || !begin || end<begin){p.invalid=true;return;}
        ++p.counts[stage];p.bytes[stage]+=size;
    }
};
static void trace_cases(const fs::path &root){
    const uint64_t size=2*65536+97;
    const auto path=root/"trace-raw-diagnostic.bin";
    const auto result=save(root,path,size,false);
    trace_probe trace;stream_options o;o.cache_root=root.u8string();o.maximum_logical_bytes=size;
    o.trace_sink=trace_probe::collect;o.trace_data=&trace;
    auto reader=stream_reader::open(path.u8string(),result,o);
    const auto before=reader->metrics();
    const auto raw=reader->diagnostic_raw_read();
    CHECK(raw.read_bytes==result.physical_bytes && raw.io_requests==raw.io_completion_packets);
    CHECK(raw.io_pending_requests==0 && raw.io_submitting_requests==0);
    CHECK(trace.counts[storage_trace_raw_read]>0 && trace.bytes[storage_trace_raw_read]==result.physical_bytes);
    CHECK(trace.counts[storage_trace_hash]==0 && trace.counts[storage_trace_copy]==0);
    CHECK(reader->metrics().read_bytes==before.read_bytes); // Raw control does not verify/populate the reader.
    uint64_t delivered=0;
    reader->visit_verified(0,size,[&](uint64_t at,const unsigned char *data,size_t count){
        for(size_t i=0;i<count;++i)CHECK(data[i]==pattern(at+i));delivered+=count;
    });
    reader->verify_all();reader->cancel_and_drain();
    CHECK(delivered==size && trace.counts[storage_trace_read]>0);
    CHECK(trace.counts[storage_trace_hash]==result.leaf_count && trace.counts[storage_trace_copy]>0);
    CHECK(!trace.invalid);
    reader.reset();
    // A raw diagnostic is explicitly NOT integrity success: corruption must
    // still be caught by the subsequent real verification.
    flip(path,33);auto damaged=stream_reader::open(path.u8string(),result,o);
    CHECK(damaged->diagnostic_raw_read().read_bytes==result.physical_bytes);
    rejects([&]{damaged->verify_all();});damaged.reset();flip(path,33);
}
int main(int argc,char**argv){try{
    CHECK(argc==2);const auto root=fs::absolute(fs::u8path(argv[1]));CHECK(root.root_name()==L"D:");CHECK(!fs::exists(root));fs::create_directories(root);
    const auto initial=shared_workspace().snapshot().reserved_bytes;
    {
        stream_options geometry;geometry.cache_root=root.u8string();
        constexpr uint64_t larger_than_old_ceiling=160'000'000'000ull;
        CHECK(stream_physical_size_bound(larger_than_old_ceiling,geometry)>larger_than_old_ceiling);
        rejects([&]{stream_physical_size_bound(maximum_file_offset,geometry);});
        geometry.logical_bytes=65536;geometry.reserve_disk_bytes=UINT64_MAX;
        const auto refused=root/"device-reserve-refused.new";
        rejects([&]{stream_writer::create(refused.u8string(),geometry);});
        CHECK(!fs::exists(refused));
    }
    for(uint64_t bytes:{0ull,60ull,65537ull}){
        const auto path=root/("small-"+std::to_string(bytes)+".bin");const auto result=save(root,path,bytes,true);
        stream_options o;o.cache_root=root.u8string();o.maximum_logical_bytes=bytes;
        auto reader=stream_reader::open(path.u8string(),result,o);std::vector<unsigned char>out(size_t(bytes),0);
        reader->read_at(0,out.data(),out.size());for(size_t i=0;i<out.size();++i)CHECK(out[i]==pattern(i));
        reader->verify_all();const auto telemetry=reader->metrics();setup_metrics(telemetry);CHECK(telemetry.normal_io_priority_set_succeeded && telemetry.normal_io_priority_error==0);CHECK(std::isfinite(telemetry.authentication_tail_ms) && telemetry.authentication_tail_ms>=0);CHECK(telemetry.read_bytes==result.physical_bytes);reader.reset();
        if(bytes==60)CHECK(result.physical_bytes<=1024*1024);
    }
#ifdef _WIN32
    // Mock only the backend registration boundary: one charged ring is tried
    // once, registration failure keeps the pageable round-trip intact, and a
    // successful registration is released only after each stream is drained.
    {
        constexpr uint64_t pin_bytes=65537;
        const auto path=root/"staging-pin-roundtrip.bin";
        stream_options options;options.cache_root=root.u8string();options.logical_bytes=options.maximum_logical_bytes=pin_bytes;
        const auto temporary=path.u8string()+".new";
        staging_pin_mock writer_mock;writer_mock.accept=true;active_staging_pin_mock=&writer_mock;
        auto writer=stream_writer::create(temporary,options);
        CHECK(writer->pin_staging(mock_register_staging,mock_unregister_staging));
        CHECK(writer->pin_staging(mock_register_staging,mock_unregister_staging));
        CHECK(writer_mock.registrations==1 && writer_mock.bytes>0 && writer_mock.bytes<=64ull*1024*1024);
        uint64_t written=0;
        while(written<pin_bytes){auto buffer=writer->acquire_buffer();const size_t n=size_t(std::min<uint64_t>(buffer.capacity,pin_bytes-written));
            for(size_t i=0;i<n;++i)buffer.data[i]=pattern(written+i);writer->commit_buffer(n);written+=n;}
        const auto expected=writer->finish();CHECK(expected.metrics.staging_pin_attempted && expected.metrics.staging_pin_succeeded);
        CHECK(expected.metrics.staging_pinned_bytes==writer_mock.bytes);writer->publish_as(path.u8string());
        writer->cancel_and_drain();CHECK(writer_mock.unregistrations==0);writer_mock.drained=true;writer.reset();
        CHECK(writer_mock.unregistrations==1 && !writer_mock.bad_range && !writer_mock.early_unregister);active_staging_pin_mock=nullptr;

        auto check_reader=[&](bool accept){
            staging_pin_mock mock;mock.accept=accept;active_staging_pin_mock=&mock;
            auto reader=stream_reader::open(path.u8string(),expected,options);
            CHECK(reader->pin_staging(mock_register_staging,mock_unregister_staging)==accept);
            CHECK(reader->pin_staging(mock_register_staging,mock_unregister_staging)==accept);
            CHECK(mock.registrations==1 && mock.bytes>0 && mock.bytes<=64ull*1024*1024);
            const auto m=reader->metrics();CHECK(m.staging_pin_attempted && m.staging_pin_succeeded==accept && m.staging_pin_fallback==!accept);
            if(accept)CHECK(m.staging_pinned_bytes==mock.bytes);else CHECK(m.staging_pinned_bytes==0);
            std::vector<unsigned char> actual(static_cast<size_t>(pin_bytes),0);reader->read_at(0,actual.data(),actual.size());
            for(size_t i=0;i<actual.size();++i)CHECK(actual[i]==pattern(i));
            reader->verify_all();reader->cancel_and_drain();CHECK(mock.unregistrations==0);
            mock.drained=true;reader.reset();CHECK(mock.unregistrations==(accept?1u:0u));
            CHECK(!mock.bad_range && !mock.early_unregister);active_staging_pin_mock=nullptr;
        };
        check_reader(false);check_reader(true);
        const size_t padded=size_t((pin_bytes+expected.alignment_bytes-1)/expected.alignment_bytes*expected.alignment_bytes-pin_bytes);
        std::vector<unsigned char> tail(padded,0xff);std::ifstream file(path,std::ios::binary);CHECK(bool(file));
        file.seekg(std::streamoff(pin_bytes));file.read(reinterpret_cast<char*>(tail.data()),std::streamsize(tail.size()));CHECK(bool(file));
        CHECK(std::all_of(tail.begin(),tail.end(),[](unsigned char b){return b==0;}));
    }
#endif
    // Reservation is opt-in and must never advance EOF or initialize data.
    // Unknown length must ignore the option rather than reserving its maximum.
    for(bool unknown:{false,true}){
        const uint64_t n=65537;const auto path=root/(unknown?"reserve-unknown.bin":"reserve-known.bin");
        const auto result=save(root,path,n,unknown,true);
        const auto & m=result.metrics;const auto & before=m.write_submit.before_first_write;
        CHECK(before.queried && before.valid && before.eof_bytes==0);
        CHECK(m.guard_checks>0);
        if(unknown){CHECK(!m.reserve_extents_attempted && !m.reserve_extents_succeeded);
            CHECK(m.reserve_extents_bytes==0 && m.reserve_extents_ms==0 && m.reserve_extents_error==0);
            CHECK(before.allocation_bytes==0);
        }else{CHECK(m.reserve_extents_attempted);CHECK(m.reserve_extents_bytes==result.physical_bytes);
            CHECK(std::isfinite(m.reserve_extents_ms) && m.reserve_extents_ms>=0);
            CHECK(m.reserve_extents_succeeded && m.reserve_extents_error==0);
            CHECK(before.allocation_bytes>=result.physical_bytes);
        }
        stream_options read;read.cache_root=root.u8string();read.maximum_logical_bytes=n;
        auto reader=stream_reader::open(path.u8string(),result,read);
        std::vector<unsigned char> actual(size_t(n),0);reader->read_at(0,actual.data(),actual.size());
        for(size_t i=0;i<actual.size();++i)CHECK(actual[i]==pattern(i));
        reader->verify_all();reader->cancel_and_drain();const auto restored=reader->metrics();
        CHECK(restored.read_bytes==result.physical_bytes && restored.read_reread_bytes==0);
        CHECK(restored.guard_checks>0 && restored.io_requests==restored.io_completion_packets);
    }
    // Exact EOF presizing is separate from extent reservation. It must not
    // publish an unwritten generation or skip payload integrity/padding checks.
    for(bool unknown:{false,true}){
        const uint64_t n=65537;const auto path=root/(unknown?"presize-unknown.bin":"presize-known.bin");
        const auto result=save(root,path,n,unknown,false,true);const auto & m=result.metrics;
        CHECK(!m.reserve_extents_attempted);CHECK(m.guard_checks>0);
        const auto & before=m.write_submit.before_first_write;CHECK(before.queried && before.valid);
        if(unknown){CHECK(!m.presize_file_attempted && !m.presize_file_succeeded);
            CHECK(m.presize_file_bytes==0 && m.presize_file_error==0 && m.presize_file_ms==0);CHECK(before.eof_bytes==0);
        }else{CHECK(m.presize_file_attempted && m.presize_file_succeeded && m.presize_file_error==0);
            CHECK(m.presize_file_bytes==result.physical_bytes && before.eof_bytes==result.physical_bytes);
            CHECK(std::isfinite(m.presize_file_ms) && m.presize_file_ms>=0);}
        stream_options options;options.cache_root=root.u8string();options.maximum_logical_bytes=n;
        auto reader=stream_reader::open(path.u8string(),result,options);std::vector<unsigned char> actual(size_t(n),0);
        reader->read_at(0,actual.data(),actual.size());for(size_t i=0;i<actual.size();++i)CHECK(actual[i]==pattern(i));
        reader->verify_all();reader->cancel_and_drain();const auto restored=reader->metrics();
        CHECK(restored.read_bytes==result.physical_bytes && restored.read_reread_bytes==0);
        CHECK(restored.guard_checks>0 && restored.io_requests==restored.io_completion_packets);reader.reset();
        auto scratch=shared_workspace().try_acquire(128*1024);CHECK(bool(scratch));
        std::ifstream file(path,std::ios::binary);CHECK(bool(file));file.seekg(std::streamoff(n));
        const size_t padding=size_t((n+result.alignment_bytes-1)/result.alignment_bytes*result.alignment_bytes-n);
        std::vector<unsigned char> tail(padding,0xff);file.read(reinterpret_cast<char*>(tail.data()),std::streamsize(tail.size()));CHECK(bool(file));
        CHECK(std::all_of(tail.begin(),tail.end(),[](unsigned char b){return b==0;}));
    }
    {
        stream_options options;options.cache_root=root.u8string();options.logical_bytes=options.maximum_logical_bytes=65537;options.presize_file=true;
        const auto temporary=root/"presize-incomplete.new",destination=root/"presize-incomplete.bin";
        auto writer=stream_writer::create(temporary.u8string(),options);CHECK(fs::exists(temporary));
        unsigned char partial[13]={};writer->append(partial,sizeof(partial));
        rejects([&]{writer->publish_as(destination.u8string());});rejects([&]{writer->finish();});
        writer->cancel_and_drain();writer.reset();CHECK(!fs::exists(temporary) && !fs::exists(destination));
    }
#ifdef _WIN32
    // Sparse marking uses ordinary safe zero semantics, never uninitialized
    // VDL. Full payload, padding, table and footer are still ordinary writes.
    for(bool unknown:{false,true}){
        const uint64_t n=2*65536+97;const auto path=root/(unknown?"sparse-unknown.bin":"sparse-known.bin");
        const auto result=save(root,path,n,unknown,false,false,true);const auto & m=result.metrics;
        const auto & before=m.write_submit.before_first_write;CHECK(before.queried && before.valid);
        if(unknown){CHECK(!m.sparse_presize_attempted && !m.sparse_presize_succeeded && !m.presize_file_attempted);
            CHECK(m.sparse_presize_error==0 && m.sparse_presize_ms==0 && before.eof_bytes==0);
        }else{CHECK(m.sparse_presize_attempted && m.sparse_presize_succeeded && m.sparse_presize_error==0);
            CHECK(m.sparse_presize_attributes_valid && (m.sparse_presize_file_attributes&FILE_ATTRIBUTE_SPARSE_FILE));
            CHECK(m.presize_file_succeeded && before.eof_bytes==result.physical_bytes);
            CHECK(std::isfinite(m.sparse_presize_ms) && m.sparse_presize_ms>=0);}
        stream_options options;options.cache_root=root.u8string();options.maximum_logical_bytes=n;
        auto reader=stream_reader::open(path.u8string(),result,options);std::vector<unsigned char> actual(size_t(n),0);
        reader->read_at(0,actual.data(),actual.size());for(size_t i=0;i<actual.size();++i)CHECK(actual[i]==pattern(i));
        reader->verify_all();reader->cancel_and_drain();CHECK(reader->metrics().io_requests==reader->metrics().io_completion_packets);reader.reset();
        const DWORD attributes=GetFileAttributesW(path.c_str());CHECK(attributes!=INVALID_FILE_ATTRIBUTES);
        CHECK(bool(attributes&FILE_ATTRIBUTE_SPARSE_FILE)==!unknown);
        struct query_handle{HANDLE value=INVALID_HANDLE_VALUE;~query_handle(){if(value!=INVALID_HANDLE_VALUE)CloseHandle(value);}} query;
        query.value=CreateFileW(path.c_str(),FILE_READ_ATTRIBUTES,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_FLAG_OPEN_REPARSE_POINT,nullptr);
        CHECK(query.value!=INVALID_HANDLE_VALUE);FILE_STANDARD_INFO info={};CHECK(GetFileInformationByHandleEx(query.value,FileStandardInfo,&info,sizeof(info)));
        CHECK(info.EndOfFile.QuadPart==LONGLONG(result.physical_bytes) && info.AllocationSize.QuadPart>=LONGLONG(n));
        auto scratch=shared_workspace().try_acquire(128*1024);CHECK(bool(scratch));std::ifstream file(path,std::ios::binary);CHECK(bool(file));
        file.seekg(std::streamoff(n));const size_t padding=size_t((n+result.alignment_bytes-1)/result.alignment_bytes*result.alignment_bytes-n);
        std::vector<unsigned char> tail(padding,0xff);file.read(reinterpret_cast<char*>(tail.data()),std::streamsize(tail.size()));CHECK(bool(file));
        CHECK(std::all_of(tail.begin(),tail.end(),[](unsigned char b){return b==0;}));CHECK(m.guard_checks>0);
    }
    {
        stream_options options;options.cache_root=root.u8string();options.logical_bytes=options.maximum_logical_bytes=65537;options.sparse_presize=true;
        const auto temporary=root/"sparse-incomplete.new",destination=root/"sparse-incomplete.bin";
        auto writer=stream_writer::create(temporary.u8string(),options);unsigned char partial[13]={};writer->append(partial,sizeof(partial));
        rejects([&]{writer->publish_as(destination.u8string());});rejects([&]{writer->finish();});
        writer->cancel_and_drain();writer.reset();CHECK(!fs::exists(temporary) && !fs::exists(destination));
    }
#endif
    {
        const uint64_t chunk=2ull*1024*1024,logical=40*chunk+97;
        const auto file=root/"sparse-header-retention.bin";
        const auto saved=save(root,file,logical,false,false,false,false,chunk);
        stream_options options;options.cache_root=root.u8string();options.maximum_logical_bytes=logical;
        auto reader=stream_reader::open(file.u8string(),saved,options);unsigned char header[13];
        for(uint64_t leaf:{0ull,25ull,30ull,35ull,40ull}){
            reader->read_at(leaf*chunk,header,sizeof(header));
            for(size_t i=0;i<sizeof(header);++i)CHECK(header[i]==pattern(leaf*chunk+i));
        }
        CHECK(reader->metrics().read_reread_bytes==0);
        reader->prefetch_view_begin(0,24*chunk);
        uint64_t delivered=0;
        reader->visit_verified_sequential(0,24*chunk,0,24*chunk,[&](uint64_t at,const unsigned char *data,size_t n){
            CHECK(at==delivered && data[0]==pattern(at) && data[n-1]==pattern(at+n-1));delivered+=n;
        });
        for(uint64_t leaf:{25ull,30ull,35ull,40ull}){
            reader->read_at(leaf*chunk,header,sizeof(header));
            for(size_t i=0;i<sizeof(header);++i)CHECK(header[i]==pattern(leaf*chunk+i));
        }
        reader->cancel_and_drain();const auto m=reader->metrics();
        CHECK(delivered==24*chunk && m.read_reread_bytes==0);
        CHECK(m.prefetch_view_reclaimed_slots==0 && m.io_job_callbacks==28);
        CHECK(!m.io_pending_requests && !m.io_submitting_requests);
    }
    const uint64_t bytes=64ull*1024*1024+97;const auto path=root/"ring.bin";const auto result=save(root,path,bytes,false);
    {
        stream_options probe;probe.cache_root=root.u8string();probe.maximum_logical_bytes=bytes;
        auto reader=stream_reader::open(path.u8string(),result,probe);
        // Ready future leaves can deny lookahead without any demanded free-slot
        // wait. Count that distinction before changing the ring geometry.
        reader->prefetch_view_begin(6*result.chunk_bytes,bytes);
        reader->visit_verified_sequential(0,13,0,bytes,[](uint64_t at,const unsigned char *data,size_t n){
            CHECK(at==0 && n==13);for(size_t i=0;i<n;++i)CHECK(data[i]==pattern(i));
        });
        reader->cancel_and_drain();const auto m=reader->metrics();
        CHECK(m.slot_wait_events==0 && m.prefetch_no_slot_events>0);
        CHECK(m.prefetch_busy_at_refusal_max==6);
    }
    {
        stream_options probe;probe.cache_root=root.u8string();probe.maximum_logical_bytes=bytes;
        auto reader=stream_reader::open(path.u8string(),result,probe);
        reader->prefetch_view_begin(6*result.chunk_bytes,bytes);
        unsigned char header[13];
        for(uint64_t i=6;i<9;++i){reader->read_at(i*result.chunk_bytes,header,sizeof(header));
            for(size_t j=0;j<sizeof(header);++j)CHECK(header[j]==pattern(i*result.chunk_bytes+j));}
        // Starting the preceding component reclaims its three disjoint, ready
        // future slots, allowing the complete six-slot read-ahead window.
        reader->prefetch_view_begin(0,6*result.chunk_bytes);
        reader->read_at(5*result.chunk_bytes,header,sizeof(header));
        for(size_t j=0;j<sizeof(header);++j)CHECK(header[j]==pattern(5*result.chunk_bytes+j));
        reader->cancel_and_drain();const auto m=reader->metrics();
        CHECK(m.prefetch_view_reclaimed_slots==3 && m.io_job_callbacks==9);
        CHECK(!m.io_pending_requests && !m.io_submitting_requests);
    }
    {
        stream_options probe;probe.cache_root=root.u8string();probe.maximum_logical_bytes=bytes;
        auto reader=stream_reader::open(path.u8string(),result,probe);
        // Finishing a sequential leaf refills the vacated slot without another
        // caller visit, but a partial leaf must remain resident for continuation.
        uint64_t delivered=0;
        reader->visit_verified_sequential(0,result.chunk_bytes/2,0,bytes,[&](uint64_t at,const unsigned char *data,size_t n){
            CHECK(at==delivered && data[0]==pattern(at) && data[n-1]==pattern(at+n-1));delivered+=n;});
        reader->visit_verified_sequential(delivered,result.chunk_bytes/2,0,bytes,[&](uint64_t at,const unsigned char *data,size_t n){
            CHECK(at==delivered && data[0]==pattern(at) && data[n-1]==pattern(at+n-1));delivered+=n;});
        // The seventh leaf is queued before any demand for it, rather than by
        // the read_at below; partial continuation did not reread leaf zero.
        CHECK(reader->metrics().prefetch_scheduled_leaves==6);
        unsigned char header[13];reader->read_at(6*result.chunk_bytes,header,sizeof(header));
        for(size_t i=0;i<sizeof(header);++i)CHECK(header[i]==pattern(6*result.chunk_bytes+i));
        reader->cancel_and_drain();const auto m=reader->metrics();
        CHECK(delivered==result.chunk_bytes && m.io_job_callbacks==7 && m.read_reread_bytes==0);
        CHECK(!m.io_pending_requests && !m.io_submitting_requests);
    }
#ifdef LLAMA_STORAGE_TESTING
    {
        stream_options probe;probe.cache_root=root.u8string();probe.maximum_logical_bytes=bytes;
        auto reader=stream_reader::open(path.u8string(),result,probe);
        struct waiter_race {stream_reader *reader;uint64_t chunk;unsigned invoked=0;} context{reader.get(),result.chunk_bytes};
        // Simulate another demand while the outer get has released its mutex
        // before waiting: authenticate the target, then exhaust the whole ring.
        test_before_next_ready_wait([](void *arg){
            auto &c=*static_cast<waiter_race *>(arg);++c.invoked;unsigned char data[13];
            for(uint64_t leaf=0;leaf<9;++leaf){c.reader->read_at(leaf*c.chunk,data,sizeof(data));
                for(size_t i=0;i<sizeof(data);++i)CHECK(data[i]==pattern(leaf*c.chunk+i));}
        },&context);
        unsigned char data[13];reader->read_at(0,data,sizeof(data));
        CHECK(context.invoked==1);
        for(size_t i=0;i<sizeof(data);++i)CHECK(data[i]==pattern(i));
        reader->cancel_and_drain();const auto m=reader->metrics();
        CHECK(!m.io_pending_requests && !m.io_submitting_requests && m.read_reread_bytes==0);
    }
#endif
    stream_options o;o.cache_root=root.u8string();o.maximum_logical_bytes=bytes;
#ifdef _WIN32
    // Two opens of the same immutable generation must report actual buffered
    // metadata I/O. No latency/speed expectation: first/second cache state varies.
    {
        auto buffered_options=o;buffered_options.buffer_metadata=true;
        FILE_ID_INFO original={};HANDLE probe=CreateFileW(path.c_str(),FILE_READ_ATTRIBUTES,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_FLAG_OPEN_REPARSE_POINT,nullptr);
        CHECK(probe!=INVALID_HANDLE_VALUE);const BOOL identified=GetFileInformationByHandleEx(probe,FileIdInfo,&original,sizeof(original));CloseHandle(probe);CHECK(identified);
        const uint64_t table_offset=(bytes+result.alignment_bytes-1)/result.alignment_bytes*result.alignment_bytes;
        for(unsigned repeat=0;repeat<2;++repeat){
            auto reader=stream_reader::open(path.u8string(),result,buffered_options);const auto m=reader->metrics();
            CHECK(m.metadata_buffered_attempted && m.metadata_buffered_succeeded && m.metadata_buffered_reopen_error==0);
            CHECK(m.metadata_io_mode==LLAMA_STORAGE_BUFFERED && m.metadata_buffered_read_bytes==result.physical_bytes-table_offset);
            CHECK(std::isfinite(m.setup_frame_read_ms) && m.setup_frame_read_ms>=0);
            for(DWORD access:{DWORD(GENERIC_WRITE),DWORD(DELETE)}){
                probe=CreateFileW(path.c_str(),access,FILE_SHARE_READ|FILE_SHARE_WRITE|FILE_SHARE_DELETE,nullptr,OPEN_EXISTING,FILE_FLAG_OPEN_REPARSE_POINT,nullptr);
                const DWORD error=probe==INVALID_HANDLE_VALUE?GetLastError():ERROR_SUCCESS;if(probe!=INVALID_HANDLE_VALUE)CloseHandle(probe);
                CHECK(probe==INVALID_HANDLE_VALUE && error==ERROR_SHARING_VIOLATION);
            }
            unsigned char header[13];reader->read_at(0,header,sizeof(header));for(size_t i=0;i<sizeof(header);++i)CHECK(header[i]==pattern(i));
            reader->cancel_and_drain();reader.reset();
            // With reader pins gone these same rights are available, proving
            // the preceding refusal was the reader share contract, not DACL.
            probe=CreateFileW(path.c_str(),GENERIC_WRITE|DELETE|FILE_READ_ATTRIBUTES,FILE_SHARE_READ|FILE_SHARE_WRITE|FILE_SHARE_DELETE,nullptr,OPEN_EXISTING,FILE_FLAG_OPEN_REPARSE_POINT,nullptr);
            CHECK(probe!=INVALID_HANDLE_VALUE);FILE_ID_INFO after={};const BOOL same=GetFileInformationByHandleEx(probe,FileIdInfo,&after,sizeof(after));CloseHandle(probe);
            CHECK(same && original.VolumeSerialNumber==after.VolumeSerialNumber && std::memcmp(original.FileId.Identifier,after.FileId.Identifier,16)==0);
        }
    }
#endif
    // Combined metadata read still authenticates the descriptor, footer and
    // table before any payload job or consumer can start.
    {
        const uint64_t table_offset=(bytes+result.alignment_bytes-1)/result.alignment_bytes*result.alignment_bytes;
        const uint64_t footer_offset=result.physical_bytes-result.alignment_bytes;
        for(uint64_t at:{table_offset,table_offset+result.leaf_count*32,footer_offset,footer_offset+64,footer_offset+96}){
            flip(path,at);rejects([&]{stream_reader::open(path.u8string(),result,o);});flip(path,at);
        }
        auto wrong=result;wrong.physical_bytes+=result.alignment_bytes;rejects([&]{stream_reader::open(path.u8string(),wrong,o);});
        wrong=result;wrong.logical_bytes=UINT64_MAX;rejects([&]{stream_reader::open(path.u8string(),wrong,o);});
        std::atomic<bool> cancelled{true};o.abort=stop;o.abort_data=&cancelled;rejects([&]{stream_reader::open(path.u8string(),result,o);});o.abort=nullptr;o.abort_data=nullptr;
    }
    // The metadata GetQCS caller remains IOCP-associated. Its runnable CPU
    // work must not exclude the sole completion worker from the same port.
    {
        auto reader=stream_reader::open(path.u8string(),result,o);
        auto observer_memory=shared_workspace().try_acquire(1024*1024+65536);CHECK(bool(observer_memory));
        std::atomic<bool> observe{false},progress{false},observer_failed{false};
        std::thread observer([&]{try{while(!observe.load(std::memory_order_relaxed)){
            const auto m=reader->metrics();
            if(m.io_completion_packets && m.io_job_callbacks)progress.store(true,std::memory_order_relaxed);
        }}catch(...){observer_failed.store(true,std::memory_order_relaxed);}});
        try{
            reader->prefetch_view_begin(0,3*result.chunk_bytes);
            const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(2);
            volatile uint64_t cpu_work=1;
            // No sleep, yield, mutex, stream call or wait on this associated
            // caller until the independent observer records worker progress.
            while(!progress.load(std::memory_order_relaxed) && std::chrono::steady_clock::now()<deadline)
                cpu_work=cpu_work*6364136223846793005ull+1;
            (void)cpu_work;
        }catch(...){observe.store(true,std::memory_order_relaxed);observer.join();throw;}
        observe.store(true,std::memory_order_relaxed);observer.join();
        CHECK(!observer_failed.load());CHECK(progress.load());
        reader->cancel_and_drain();const auto m=reader->metrics();
        CHECK(m.io_requests==m.io_completion_packets);CHECK(!m.io_pending_requests && !m.io_submitting_requests);
    }
    // A scalar metadata request must not queue speculative neighboring leaves.
    // Joining the queue makes the callback count deterministic even if a
    // regression queued neighbors but cancellation won before their reads.
    {
        auto reader=stream_reader::open(path.u8string(),result,o);unsigned char header[13];reader->read_at(0,header,sizeof(header));
        for(unsigned i=0;i<sizeof(header);++i)CHECK(header[i]==pattern(i));reader->cancel_and_drain();
        const auto m=reader->metrics();CHECK(m.io_job_callbacks==1);CHECK(m.read_unique_bytes==result.chunk_bytes);CHECK(m.read_reread_bytes==0);
    }
    // Bulk lookahead ends at the requested last leaf, not at the pool's tail.
    {
        auto reader=stream_reader::open(path.u8string(),result,o);uint64_t copied=0;
        reader->visit_verified(0,13,[&](uint64_t at,const unsigned char*data,size_t n){CHECK(at==0 && n==13);for(size_t i=0;i<n;++i)CHECK(data[i]==pattern(i));copied+=n;});
        CHECK(copied==13);reader->cancel_and_drain();const auto m=reader->metrics();CHECK(m.io_job_callbacks==1);CHECK(m.read_unique_bytes==result.chunk_bytes);
    }
    // Sparse already-authenticated headers may be evicted. Final verification
    // needs their authentication result, not a new copy of their payload.
    {
        auto reader=stream_reader::open(path.u8string(),result,o);unsigned char header[13];
        for(uint64_t at:{0ull,7ull*8*1024*1024}){reader->read_at(at,header,sizeof(header));for(unsigned i=0;i<sizeof(header);++i)CHECK(header[i]==pattern(at+i));}
        reader->verify_all();reader->cancel_and_drain();const auto m=reader->metrics();CHECK(m.read_bytes==result.physical_bytes);CHECK(m.read_reread_bytes==0);CHECK(m.io_job_callbacks==result.leaf_count);
    }
    // Initial priming is nonblocking, uses idle slots only, and does not
    // deliver bytes or declare final verification success.
    {
        auto reader=stream_reader::open(path.u8string(),result,o);reader->verify_all();CHECK(std::isfinite(reader->metrics().authentication_tail_ms));
        // Earlier coverage survives ring eviction. New duplicate lookahead
        // must not expose a final tail while its I/O/hash remains outstanding.
        reader->visit_verified_sequential(0,13,0,bytes,[&](uint64_t,const unsigned char*,size_t){const auto m=reader->metrics();if(m.io_pending_requests || m.io_submitting_requests)CHECK(std::isnan(m.authentication_tail_ms));});
        reader->verify_all();reader->cancel_and_drain();CHECK(reader->metrics().io_requests==reader->metrics().io_completion_packets);
    }
    {
        auto reader=stream_reader::open(path.u8string(),result,o);reader->prefetch_view_begin(0,3*result.chunk_bytes);reader->prefetch_view_begin(0,3*result.chunk_bytes);
        unsigned char header[13];reader->read_at(0,header,sizeof(header));for(unsigned i=0;i<sizeof(header);++i)CHECK(header[i]==pattern(i));
        reader->cancel_and_drain();const auto m=reader->metrics();CHECK(m.io_job_callbacks==3);CHECK(m.read_reread_bytes==0);CHECK(m.io_requests==m.io_completion_packets);
    }
    {
        auto reader=stream_reader::open(path.u8string(),result,o);reader->prefetch_view_begin(1,bytes);
        unsigned char header[13];reader->read_at(1,header,sizeof(header));for(unsigned i=0;i<sizeof(header);++i)CHECK(header[i]==pattern(1+i));
        reader->cancel_and_drain();CHECK(reader->metrics().io_job_callbacks==6);CHECK(reader->metrics().read_reread_bytes==0);
    }
    {
        auto reader=stream_reader::open(path.u8string(),result,o);reader->prefetch_view_begin(0,0);reader->prefetch_view_begin(1,result.chunk_bytes-1);
        rejects([&]{reader->prefetch_view_begin(1,0);});rejects([&]{reader->prefetch_view_begin(0,bytes+1);});
        reader->cancel_and_drain();CHECK(reader->metrics().io_job_callbacks==0);
    }
    {
        auto reader=stream_reader::open(path.u8string(),result,o);reader->prefetch_view_begin(0,2*result.chunk_bytes+5);
        reader->cancel_and_drain();CHECK(reader->metrics().io_job_callbacks==2);
    }
    {
        flip(path,33);bool delivered=false;rejects([&]{auto reader=stream_reader::open(path.u8string(),result,o);reader->prefetch_view_begin(0,bytes);
            reader->visit_verified(0,13,[&](uint64_t,const unsigned char*,size_t){delivered=true;});});CHECK(!delivered);flip(path,33);
    }
    {
        flip(path,2*result.chunk_bytes+33);bool delivered=false;rejects([&]{auto reader=stream_reader::open(path.u8string(),result,o);reader->prefetch_view_begin(0,bytes);
            reader->visit_verified(2*result.chunk_bytes,13,[&](uint64_t,const unsigned char*,size_t){delivered=true;});});CHECK(!delivered);flip(path,2*result.chunk_bytes+33);
    }
    {
        std::atomic<bool> cancelled{false};o.abort=stop;o.abort_data=&cancelled;auto reader=stream_reader::open(path.u8string(),result,o);reader->prefetch_view_begin(0,bytes);cancelled=true;
        rejects([&]{reader->verify_all();});reader->cancel_and_drain();const auto m=reader->metrics();CHECK(m.io_requests==m.io_completion_packets);CHECK(!m.io_pending_requests && !m.io_submitting_requests);
        reader.reset();o.abort=nullptr;o.abort_data=nullptr;
    }
    // The explicit hint may cross payload boundaries, but only within its
    // trusted view and the existing pool. Consumer spans never expand.
    {
        auto reader=stream_reader::open(path.u8string(),result,o);uint64_t delivered=0;
        reader->visit_verified_sequential(0,13,0,3*result.chunk_bytes,[&](uint64_t at,const unsigned char*data,size_t n){CHECK(at==0 && n==13);for(size_t i=0;i<n;++i)CHECK(data[i]==pattern(i));delivered+=n;});
        CHECK(delivered==13);reader->cancel_and_drain();CHECK(reader->metrics().io_job_callbacks==3);
    }
    // Global EOF admits its final partial logical leaf into the same ring.
    // A nearly identical non-EOF subview must still exclude that leaf.
    for(bool eof:{false,true})for(bool primer:{false,true}){
        const uint64_t begin=6*result.chunk_bytes,end=eof?bytes:bytes-1;
        auto reader=stream_reader::open(path.u8string(),result,o);
        if(primer){reader->prefetch_view_begin(begin,end);reader->prefetch_view_begin(begin,end);}
        else reader->visit_verified_sequential(begin,13,begin,end,[&](uint64_t at,const unsigned char*data,size_t n){
            CHECK(at==begin && n==13);for(size_t i=0;i<n;++i)CHECK(data[i]==pattern(at+i));});
        unsigned char header[13];reader->read_at(begin,header,sizeof(header));
        for(size_t i=0;i<sizeof(header);++i)CHECK(header[i]==pattern(begin+i));
        if(eof){unsigned char tail[97];reader->read_at(8*result.chunk_bytes,tail,sizeof(tail));
            for(size_t i=0;i<sizeof(tail);++i)CHECK(tail[i]==pattern(8*result.chunk_bytes+i));}
        reader->cancel_and_drain();const auto m=reader->metrics();
        CHECK(m.io_job_callbacks==(eof?3:2));CHECK(m.read_reread_bytes==0);
        CHECK(m.io_requests==m.io_completion_packets);CHECK(!m.io_pending_requests && !m.io_submitting_requests);
    }
    // A speculative partial end leaf would cross the view. Only its complete
    // predecessor is eligible until the boundary bytes are actually demanded.
    {
        auto reader=stream_reader::open(path.u8string(),result,o);reader->visit_verified_sequential(0,13,0,2*result.chunk_bytes+5,[](uint64_t,const unsigned char*,size_t){});
        reader->cancel_and_drain();CHECK(reader->metrics().io_job_callbacks==2);
    }
    {
        auto reader=stream_reader::open(path.u8string(),result,o);bool delivered=false;auto consume=[&](uint64_t,const unsigned char*,size_t){delivered=true;};
        rejects([&]{reader->visit_verified_sequential(0,13,1,bytes,consume);});rejects([&]{reader->visit_verified_sequential(0,13,0,bytes+1,consume);});
        rejects([&]{reader->visit_verified_sequential(0,UINT64_MAX,0,bytes,consume);});rejects([&]{reader->visit_verified_sequential(0,0,bytes,0,consume);});
        reader->visit_verified_sequential(0,0,0,bytes,consume);CHECK(!delivered);reader->cancel_and_drain();CHECK(reader->metrics().io_job_callbacks==0);
    }
    {
        auto reader=stream_reader::open(path.u8string(),result,o);const uint64_t begin=2*result.chunk_bytes+1,end=begin+4;uint64_t delivered=0;
        reader->visit_verified_sequential(begin,4,begin,end,[&](uint64_t at,const unsigned char*data,size_t n){CHECK(at==begin && n==4);for(size_t i=0;i<n;++i)CHECK(data[i]==pattern(at+i));delivered+=n;});
        CHECK(delivered==4);reader->cancel_and_drain();CHECK(reader->metrics().io_job_callbacks==1);
    }
    {
        auto reader=stream_reader::open(path.u8string(),result,o);const uint64_t view_end=4*result.chunk_bytes,part=result.chunk_bytes/2;uint64_t delivered=0;
        for(uint64_t at=0;at<view_end;at+=part){const auto end=at+part;
            reader->visit_verified_sequential(at,part,0,view_end,[&](uint64_t offset,const unsigned char*data,size_t n){CHECK(offset>=at && offset<=end && n<=end-offset);CHECK(data[0]==pattern(offset));CHECK(data[n-1]==pattern(offset+n-1));delivered+=n;});
        }
        CHECK(delivered==view_end);reader->verify_all();reader->cancel_and_drain();const auto m=reader->metrics();CHECK(m.read_bytes==result.physical_bytes);CHECK(m.read_reread_bytes==0);CHECK(m.io_job_callbacks==result.leaf_count);
    }
    {
        flip(path,33);bool delivered=false;rejects([&]{auto reader=stream_reader::open(path.u8string(),result,o);reader->visit_verified_sequential(0,13,0,3*result.chunk_bytes,[&](uint64_t,const unsigned char*,size_t){delivered=true;});});CHECK(!delivered);flip(path,33);
    }
    {
        std::atomic<bool> cancelled{false};o.abort=stop;o.abort_data=&cancelled;auto reader=stream_reader::open(path.u8string(),result,o);
        rejects([&]{reader->visit_verified_sequential(0,13,0,3*result.chunk_bytes,[&](uint64_t,const unsigned char*,size_t){cancelled=true;});});reader->cancel_and_drain();const auto m=reader->metrics();CHECK(m.io_requests==m.io_completion_packets);CHECK(!m.io_pending_requests && !m.io_submitting_requests);reader.reset();o.abort=nullptr;o.abort_data=nullptr;
    }
    {
        auto reader=stream_reader::open(path.u8string(),result,o);
        for(unsigned i=0;i<32;++i){unsigned char header[13];reader->read_at(0,header,sizeof(header));for(unsigned j=0;j<sizeof(header);++j)CHECK(header[j]==pattern(j));}
        uint64_t consumed=0;
        reader->visit_verified(0,bytes,[&](uint64_t at,const unsigned char*data,size_t n){CHECK(at==consumed);for(size_t i=0;i<n;++i)if(data[i]!=pattern(at+i))throw std::runtime_error("verified data mismatch");consumed+=n;});
        CHECK(consumed==bytes);const auto before=reader->metrics().read_bytes;reader->verify_all();CHECK(reader->metrics().read_bytes==before);CHECK(before==result.physical_bytes);
        const auto measured=reader->metrics();CHECK(measured.read_at_calls==32);CHECK(measured.visit_verified_calls==1);CHECK(measured.read_reread_bytes==0);CHECK(measured.hash_leaf_work_wall_sum_ms>0);CHECK(measured.io_completion_packets==measured.io_requests);
    }
    for(uint64_t at:{bytes/2,(bytes+result.alignment_bytes-1)/result.alignment_bytes*result.alignment_bytes,result.physical_bytes-1}){
        flip(path,at);std::vector<unsigned char>published(4096,0x5a);
        rejects([&]{auto reader=stream_reader::open(path.u8string(),result,o);reader->visit_verified(0,bytes,[&](uint64_t,const unsigned char*,size_t){/* isolated unpublished destination only */});reader->verify_all();});
        CHECK(std::all_of(published.begin(),published.end(),[](unsigned char v){return v==0x5a;}));flip(path,at);
    }
    {
        std::atomic<bool> cancelled{false};o.abort=stop;o.abort_data=&cancelled;auto reader=stream_reader::open(path.u8string(),result,o);
        rejects([&]{reader->visit_verified(0,bytes,[&](uint64_t,const unsigned char*,size_t){cancelled=true;});});reader->cancel_and_drain();rejects([&]{reader->verify_all();});CHECK(reader->metrics().io_completion_packets==reader->metrics().io_requests);reader.reset();o.abort=nullptr;o.abort_data=nullptr;
    }
    {
        const auto extended=std::string("\\\\?\\")+root.u8string();stream_options e;e.cache_root=extended;e.logical_bytes=1;e.maximum_logical_bytes=1;
        auto writer=stream_writer::create(extended+"\\extended.new",e);const unsigned char byte=17;writer->append(&byte,1);auto expected=writer->finish();writer->publish_as(extended+"\\extended.bin");writer.reset();
        auto reader=stream_reader::open(extended+"\\extended.bin",expected,e);unsigned char actual=0;reader->read_at(0,&actual,1);CHECK(actual==byte);reader->verify_all();reader->cancel_and_drain();rejects([&]{reader->verify_all();});
    }
    {
        const auto foreign=root/"foreign.bin",temporary=root/"foreign.new";{std::ofstream f(foreign);f<<"preserve";}
        rejects([&]{stream_writer::create(foreign.u8string(),o);});
        stream_options tiny_options=o;tiny_options.logical_bytes=1;tiny_options.maximum_logical_bytes=1;auto w=stream_writer::create(temporary.u8string(),tiny_options);const unsigned char byte=7;w->append(&byte,1);w->finish();rejects([&]{w->publish_as(foreign.u8string());});w->cancel_and_drain();w.reset();CHECK(!fs::exists(temporary));CHECK(fs::file_size(foreign)==8);
    }
#ifdef LLAMA_STORAGE_TESTING
    {stream_options c;c.cache_root=root.u8string();c.logical_bytes=c.maximum_logical_bytes=8ull*1024*1024;const auto temporary=root/"cancel-after-accept.new";
        auto writer=stream_writer::create(temporary.u8string(),c);auto buffer=writer->acquire_buffer();std::memset(buffer.data,0xa7,buffer.capacity);test_cancel_next_accepted_submission();writer->commit_buffer(buffer.capacity);
        rejects([&]{writer->finish();});writer->cancel_and_drain();writer.reset();CHECK(!fs::exists(temporary));const auto h=snapshot_stream_transfers();CHECK(h.count>0);const auto&record=h.records[h.count-1];CHECK(!record.succeeded && record.stage==stream_transfer_stage::failed_or_cancelled);
        CHECK(record.metrics.io_cancel_during_submit==1);CHECK(record.metrics.io_post_accept_cancelled==1);CHECK(record.metrics.io_peak_submitting==1);CHECK(record.metrics.io_requests==1);CHECK(record.metrics.io_completion_packets==1);CHECK(record.metrics.io_job_callbacks==1);
        CHECK(record.metrics.io_pending_requests==0 && record.metrics.io_submitting_requests==0);CHECK(record.metrics.io_sync_accepted_requests+record.metrics.io_async_accepted_requests==1);
    }
#endif
    trace_cases(root);
    ring_reuse_cases(root);
    CHECK(shared_workspace().snapshot().reserved_bytes==initial);CHECK(shared_workspace().snapshot().peak_reserved_bytes<=workspace_limit_bytes);
    {auto history=snapshot_stream_transfers();CHECK(history.available && history.count==stream_status_capacity);for(size_t i=1;i<history.count;++i)CHECK(history.records[i].sequence>history.records[i-1].sequence);
        std::string long_reason(400,'x');stream_metrics m;record_stream_transfer(m,LLAMA_STORAGE_WRITE,true,stream_transfer_stage::payload_finished,long_reason.c_str());history=snapshot_stream_transfers();const auto &last=history.records[history.count-1];CHECK(last.stage==stream_transfer_stage::payload_finished);CHECK(last.reason[254]=='x' && last.reason[255]=='\0');}
    std::cout<<"PASS storage_stream checks="<<checks<<" ring_logical_bytes="<<bytes<<" no_GPU=true fixture="<<root.u8string()<<"\n";return 0;
}catch(const std::exception&e){std::cerr<<"FAIL "<<e.what()<<"\n";return 1;}}
