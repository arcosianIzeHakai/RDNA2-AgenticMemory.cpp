// Small D-owned component fixtures only. No context/model, overwrite or migration.
#include "llama-storage-file.h"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
namespace fs=std::filesystem;
using namespace llama_storage_standalone;
static unsigned checks=0;
#define CHECK(x) do{++checks;if(!(x))throw std::runtime_error(std::to_string(__LINE__)+": " #x);}while(false)
template<class F>static void rejects(F f){bool rejected=false;try{f();}catch(const std::exception&){rejected=true;}CHECK(rejected);}
static unsigned char pattern(uint64_t i){return static_cast<unsigned char>((i*17+31)%251);}
static bool stop(void * p){return static_cast<std::atomic<bool> *>(p)->load();}
static void flip(const fs::path & p,uint64_t at){std::fstream f(p,std::ios::binary|std::ios::in|std::ios::out);CHECK(bool(f));f.seekg(std::streamoff(at));char c=0;f.read(&c,1);CHECK(bool(f));c^=1;f.seekp(std::streamoff(at));f.write(&c,1);f.flush();CHECK(bool(f));}
static header layout(){header h;h.type=kind::slot;h.name_space[0]=1;h.nonce[0]=2;uint64_t next=header_bytes;
    for(size_t i=0;i<4;++i){const uint64_t n=i==0?65537:17+i;h.views[i]={next,n};next+=n;}h.logical_bytes=next;return h;}
int main(int argc,char ** argv){try{
    CHECK(argc==2);const auto root=fs::absolute(fs::u8path(argv[1])).lexically_normal();
    const auto parent=fs::absolute(root.parent_path()).lexically_normal();
    CHECK(root.root_name()==L"D:" && root!=parent && root.parent_path()==parent && !fs::exists(root));
    CHECK(fs::is_directory(parent));CHECK(fs::create_directory(root));
    const auto initial=llama_storage::shared_workspace().snapshot().reserved_bytes;
    const auto h=layout();const auto path=root/"portable-state.bin",temp=root/"portable-state.new";
    llama_storage::stream_options o;o.cache_root=root.u8string();o.integrity_chunk_bytes=65536;o.maximum_logical_bytes=h.logical_bytes;
    {
        auto bad=h;bad.views[0].offset++;rejects([&]{fresh_file_writer::create(temp.u8string(),path.u8string(),bad,o);});
        CHECK(!fs::exists(temp) && !fs::exists(path));
        rejects([&]{fresh_file_writer::create(path.u8string(),path.u8string(),h,o);});CHECK(!fs::exists(path));
        auto wrong=o;wrong.logical_bytes=h.logical_bytes+1;rejects([&]{fresh_file_writer::create(temp.u8string(),path.u8string(),h,wrong);});CHECK(!fs::exists(temp));
    }
    llama_storage::stream_result saved;
    {
        auto w=fresh_file_writer::create(temp.u8string(),path.u8string(),h,o);
        CHECK(fs::exists(temp) && !fs::exists(path));
        rejects([&]{w->finish_and_publish();});
        unsigned char value=7;rejects([&]{w->append(1,&value,1);});
        uint64_t written=0;
        while(written<h.views[0].length){auto b=w->acquire_buffer(0);CHECK(b.capacity<=h.views[0].length-written);
            rejects([&]{w->acquire_buffer(0);});rejects([&]{w->commit_buffer(b.capacity+1);});
            for(size_t i=0;i<b.capacity;++i)b.data[i]=pattern(written+i);
            const auto n=b.capacity;w->commit_buffer(n);written+=n;
        }
        for(size_t i=1;i<4;++i){unsigned char data[32];std::memset(data,int(10+i),sizeof(data));w->append(i,data,size_t(h.views[i].length));}
        saved=w->finish_and_publish();CHECK(saved.logical_bytes==h.logical_bytes);CHECK(!fs::exists(temp) && fs::exists(path));
        rejects([&]{w->finish_and_publish();});
    }
    {
        auto r=managed_file_reader::open(path.u8string(),o);CHECK(r->provenance()==trust::self_checked_user_file);
        CHECK(r->layout().type==kind::slot && r->descriptor().root==saved.root);
        unsigned char first=0;r->read_at(0,0,&first,1);CHECK(first==pattern(0));
        uint64_t copied=0;r->visit_verified(0,0,h.views[0].length,[&](uint64_t at,const unsigned char * p,size_t n){
            CHECK(at==copied);for(size_t i=0;i<n;++i)CHECK(p[i]==pattern(at+i));copied+=n;});CHECK(copied==h.views[0].length);
        for(size_t i=1;i<4;++i){unsigned char data[32]{};r->read_at(i,0,data,size_t(h.views[i].length));for(size_t j=0;j<h.views[i].length;++j)CHECK(data[j]==10+i);}
        unsigned char sentinel=0xa5;rejects([&]{r->read_at(0,h.views[0].length,&sentinel,1);});CHECK(sentinel==0xa5);
        rejects([&]{r->read_at(0,UINT64_MAX,&sentinel,1);});rejects([&]{r->read_at(5,0,&sentinel,0);});
        HANDLE bad=CreateFileW(path.c_str(),GENERIC_WRITE,FILE_SHARE_READ,nullptr,OPEN_EXISTING,0,nullptr);
        bool denied=bad==INVALID_HANDLE_VALUE;if(!denied)CloseHandle(bad);CHECK(denied);
        bad=CreateFileW(path.c_str(),DELETE,FILE_SHARE_READ,nullptr,OPEN_EXISTING,0,nullptr);
        denied=bad==INVALID_HANDLE_VALUE;if(!denied)CloseHandle(bad);CHECK(denied);
        const auto m=r->verify_all();CHECK(m.read_bytes>=saved.physical_bytes);r->cancel_and_drain();rejects([&]{r->verify_all();});
    }
    // Fresh publication must not replace an existing public state.
    {
        const auto colliding=root/"collision.new";auto w=fresh_file_writer::create(colliding.u8string(),path.u8string(),h,o);
        for(size_t v=0;v<4;++v){uint64_t n=0;while(n<h.views[v].length){auto b=w->acquire_buffer(v);std::memset(b.data,0,b.capacity);const auto k=b.capacity;w->commit_buffer(k);n+=k;}}
        rejects([&]{w->finish_and_publish();});w.reset();CHECK(!fs::exists(colliding));
        auto r=managed_file_reader::open(path.u8string(),o);CHECK(r->descriptor().root==saved.root);r->verify_all();
    }
    // Portability means copying this ONE file is sufficient: no pointer/sidecar.
    {
        const auto copy=root/"copied-portable-state.bin";CHECK(fs::copy_file(path,copy));
        auto r=managed_file_reader::open(copy.u8string(),o);CHECK(r->descriptor().root==saved.root);r->verify_all();
    }
    // A different valid file has its own self-checked root, never borrowed trust
    // from the first file. The explicit expected-root engine path rejects it.
    {
        const auto different=root/"different.bin";auto w=fresh_file_writer::create((root/"different.new").u8string(),different.u8string(),h,o);
        for(size_t v=0;v<4;++v){uint64_t done=0;while(done<h.views[v].length){auto b=w->acquire_buffer(v);std::memset(b.data,0x55,b.capacity);const auto n=b.capacity;w->commit_buffer(n);done+=n;}}
        const auto changed=w->finish_and_publish();CHECK(changed.root!=saved.root);
        auto r=managed_file_reader::open(different.u8string(),o);CHECK(r->descriptor().root==changed.root);r->verify_all();r.reset();
        rejects([&]{llama_storage::stream_reader::open(different.u8string(),saved,o);});
        auto matching=llama_storage::stream_reader::open(path.u8string(),saved,o);
        CHECK(matching->provenance()==llama_storage::stream_provenance::expected_root);matching->verify_all();
    }
    // Corrupt an owned COPY, never the good saved file or an existing dataset.
    {
        const auto broken=root/"bad-payload.bin";CHECK(fs::copy_file(path,broken));flip(broken,header_bytes+65536);
        auto r=managed_file_reader::open(broken.u8string(),o);unsigned char out=0xa5;
        rejects([&]{r->read_at(0,65536,&out,1);});CHECK(out==0xa5);rejects([&]{r->verify_all();});
    }
    {
        const auto broken=root/"bad-footer.bin";CHECK(fs::copy_file(path,broken));flip(broken,saved.physical_bytes-1);
        rejects([&]{managed_file_reader::open(broken.u8string(),o);});
        const auto truncated=root/"truncated.bin";CHECK(fs::copy_file(path,truncated));fs::resize_file(truncated,saved.physical_bytes-1);
        rejects([&]{managed_file_reader::open(truncated.u8string(),o);});
    }
    {
        std::atomic<bool> cancelled{true};auto cancelled_options=o;cancelled_options.abort=stop;cancelled_options.abort_data=&cancelled;
        const auto cancelled_temp=root/"cancel.new",cancelled_path=root/"cancel.bin";
        rejects([&]{fresh_file_writer::create(cancelled_temp.u8string(),cancelled_path.u8string(),h,cancelled_options);});
        CHECK(!fs::exists(cancelled_path) && !fs::exists(cancelled_temp));
        rejects([&]{managed_file_reader::open(path.u8string(),cancelled_options);});
    }
    CHECK(llama_storage::shared_workspace().snapshot().reserved_bytes==initial);
    CHECK(llama_storage::shared_workspace().snapshot().peak_reserved_bytes<=llama_storage::workspace_limit_bytes);
    std::cout<<"PASS storage_file checks="<<checks<<" scope=fresh_single_file_component_no_overwrite_no_model_no_GPU fixture="<<root.u8string()<<"\n";return 0;
}catch(const std::exception & e){std::cerr<<"FAIL "<<e.what()<<"\n";return 1;}}
