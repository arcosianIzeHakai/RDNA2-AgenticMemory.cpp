#define NOMINMAX
#include "rdna2_conditioning_store.h"
#include "conditioning/conditioner.h"
#include "conditioning/textual_inversion.h"
#include <windows.h>
#include <wincrypt.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace rdna2_store {
namespace {
namespace fs = std::filesystem;
using Digest = std::array<uint8_t,32>;
constexpr size_t block_size = 1024*1024;
constexpr uint8_t magic[8]={'R','D','N','A','2','C','0','1'};
struct Config { fs::path dir; std::string identity; uint64_t budget=0; };
thread_local Config config;
std::atomic<uint64_t> hit{0}, miss{0}, writes{0}, errors{0}, sequence{0}, ram_hit{0}, ram_miss{0};
std::mutex error_mutex;
std::string last_error_text;
void set_last_error(const std::string& text) {
    std::lock_guard<std::mutex> lock(error_mutex);
    last_error_text=text;
}
void require(bool ok) { if(!ok)throw std::runtime_error("Invalid conditioning cache entry"); }

class Hash {
    HCRYPTPROV provider=0;
    HCRYPTHASH hash=0;
public:
    Hash() {
        require(CryptAcquireContextW(&provider,nullptr,nullptr,PROV_RSA_AES,CRYPT_VERIFYCONTEXT));
        if(!CryptCreateHash(provider,CALG_SHA_256,0,0,&hash)) {
            CryptReleaseContext(provider,0);provider=0;throw std::runtime_error("SHA256 initialization failed");
        }
    }
    Hash(const Hash&)=delete;
    ~Hash(){if(hash)CryptDestroyHash(hash);if(provider)CryptReleaseContext(provider,0);}
    void add(const void* data,size_t size) {
        auto p=static_cast<const uint8_t*>(data);
        while(size) {DWORD n=DWORD(std::min(size,block_size));require(CryptHashData(hash,p,n,0));p+=n;size-=n;}
    }
    Digest finish() {
        Digest d{};DWORD len=DWORD(d.size());require(CryptGetHashParam(hash,HP_HASHVAL,d.data(),&len,0) && len==d.size());return d;
    }
};

void write_all(HANDLE file,const void* data,size_t size) {
    auto p=static_cast<const uint8_t*>(data);
    while(size){DWORD n=DWORD(std::min(size,block_size)),done=0;require(WriteFile(file,p,n,&done,nullptr)&&done==n);p+=n;size-=n;}
}
struct Writer {
    Hash hash;
    HANDLE file=INVALID_HANDLE_VALUE;
    uint64_t size=0;
    explicit Writer(HANDLE f=INVALID_HANDLE_VALUE):file(f){}
    void raw(const void* p,size_t n) {
        require(n<=UINT64_MAX-size);size+=n;
        if(n){hash.add(p,n);if(file!=INVALID_HANDLE_VALUE)write_all(file,p,n);}
    }
    void u32(uint32_t x){uint8_t b[4];for(int i=0;i<4;++i)b[i]=uint8_t(x>>(8*i));raw(b,4);}
    void u64(uint64_t x){uint8_t b[8];for(int i=0;i<8;++i)b[i]=uint8_t(x>>(8*i));raw(b,8);}
    void str(const std::string& s){u64(s.size());raw(s.data(),s.size());}
    void f32(float f){uint32_t x;std::memcpy(&x,&f,4);u32(x);}
    template<class T> void tensor(const sd::Tensor<T>& t) {
        static_assert(sizeof(T)==4,"Only 32-bit conditioning tensors are supported");
        u32(std::is_same_v<T,float>?1:2);u64(t.shape().size());
        for(auto d:t.shape()){require(d>=0);u64(uint64_t(d));}
        u64(t.values().size());require(t.values().size()<=SIZE_MAX/sizeof(T));
        raw(t.data(),t.values().size()*sizeof(T));
    }
    template<class T> void tensors(const std::vector<sd::Tensor<T>>& v){
        u64(v.size());for(const auto& t:v)tensor(t);
    }
};

struct Reader {
    std::ifstream& file;
    uint64_t remaining, budget;
    void raw(void* p,size_t n) {
        require(n<=remaining);
        auto out=static_cast<uint8_t*>(p);size_t left=n;
        while(left){size_t chunk=std::min(left,block_size);file.read(reinterpret_cast<char*>(out),std::streamsize(chunk));require(bool(file));out+=chunk;left-=chunk;}
        remaining-=n;
    }
    void charge(uint64_t n){require(n<=budget);budget-=n;}
    uint32_t u32(){uint8_t b[4];raw(b,4);uint32_t x=0;for(int i=0;i<4;++i)x|=uint32_t(b[i])<<(8*i);return x;}
    uint64_t u64(){uint8_t b[8];raw(b,8);uint64_t x=0;for(int i=0;i<8;++i)x|=uint64_t(b[i])<<(8*i);return x;}
    size_t count(size_t minimum,size_t allocation) {
        auto n=u64();require(n<=SIZE_MAX && (!minimum||n<=remaining/minimum) &&
                             (!allocation||n<=budget/allocation));
        charge(n*allocation);return size_t(n);
    }
    template<class T> sd::Tensor<T> tensor() {
        require(u32()==(std::is_same_v<T,float>?1u:2u));
        auto rank=u64();require(rank<=8);
        std::vector<int64_t> shape;uint64_t elements=rank?1:0;
        for(uint64_t i=0;i<rank;++i){
            auto d=u64();require(d<=uint64_t(INT64_MAX) && (!d||elements<=uint64_t(INT64_MAX)/d));
            elements*=d;shape.push_back(int64_t(d));
        }
        auto n=u64();
        require(n==elements && n<=SIZE_MAX/sizeof(T) && n<=remaining/sizeof(T) && n<=budget/sizeof(T));
        charge(n*sizeof(T));std::vector<T> values(size_t(n),T{});raw(values.data(),values.size()*sizeof(T));
        return sd::Tensor<T>(std::move(shape),std::move(values));
    }
    template<class T> std::vector<sd::Tensor<T>> tensors() {
        auto n=count(20,sizeof(sd::Tensor<T>));std::vector<sd::Tensor<T>> out;out.reserve(n);
        for(size_t i=0;i<n;++i)out.push_back(tensor<T>());return out;
    }
};

Digest key(const ConditionerParams& p) {
    Writer w;w.str("rdna2-conditioning-key-v1");w.str(config.identity);
    w.str(p.text);w.u32(uint32_t(p.clip_skip));w.u32(uint32_t(p.width));w.u32(uint32_t(p.height));
    w.u32(p.zero_out_masked);w.u32(p.raw);w.u32(p.system_prompt.has_value());
    if(p.system_prompt)w.str(*p.system_prompt);
    w.u32(p.prompt_input!=nullptr);
    if(p.prompt_input){w.u64(p.prompt_input->size());for(const auto& x:*p.prompt_input){
        w.u32(uint32_t(x.type));w.str(x.content);w.f32(x.weight);w.u32(bool(x.image));
        if(x.image)w.tensor(*x.image);
    }}
    w.u32(p.ref_images!=nullptr);if(p.ref_images)w.tensors(*p.ref_images);
    w.u32(p.minimax_h3_references!=nullptr);
    if(p.minimax_h3_references){w.u64(p.minimax_h3_references->size());for(const auto& x:*p.minimax_h3_references){
        w.u32(uint32_t(x.kind));w.tensors(x.frames);w.u64(x.timestamps.size());for(float f:x.timestamps)w.f32(f);
    }}
    w.u32(bool(p.textual_inversion));
    if(p.textual_inversion){
        const auto& t=*p.textual_inversion;
        auto stamps=[&](const ModelLoader::Dependencies& v){w.u64(v.size());for(const auto& s:v){
            w.str(s.path);w.u64(s.size);w.u64(uint64_t(s.modified.time_since_epoch().count()));w.u32(s.exists);
        }};
        stamps(t.sources);stamps(t.dependencies);w.tensor(t.first);w.tensor(t.second);
        w.u64(t.token_ranges.size());for(const auto& x:t.token_ranges){w.str(x.first);w.u32(uint32_t(x.second.first));w.u32(uint32_t(x.second.second));}
    }
    return w.hash.finish();
}
void encode(Writer& w,const SDCondition& c) {
    w.tensor(c.c_crossattn);w.tensor(c.c_vector);w.tensor(c.c_concat);
    w.tensor(c.c_t5_ids);w.tensor(c.c_t5_weights);w.tensor(c.c_input_ids);
    w.tensor(c.c_position_ids);w.tensor(c.c_token_types);w.tensor(c.c_vinput_mask);
    w.u64(c.c_image_embeds.size());for(const auto& x:c.c_image_embeds){w.u32(uint32_t(x.first));w.tensor(x.second);}
    w.tensors(c.c_ref_images);w.tensors(c.c_ref_audios);
    w.u64(c.c_reference_blocks.size());for(const auto& x:c.c_reference_blocks){
        w.u32(uint32_t(x.kind));w.u32(uint32_t(x.video_index));w.u32(uint32_t(x.audio_index));w.u32(uint32_t(x.frame_index));
    }
    w.tensors(c.extra_c_crossattns);
}
SDCondition decode(Reader& r) {
    SDCondition c;
    c.c_crossattn=r.tensor<float>();c.c_vector=r.tensor<float>();c.c_concat=r.tensor<float>();
    c.c_t5_ids=r.tensor<int32_t>();c.c_t5_weights=r.tensor<float>();c.c_input_ids=r.tensor<int32_t>();
    c.c_position_ids=r.tensor<int32_t>();c.c_token_types=r.tensor<int32_t>();c.c_vinput_mask=r.tensor<int32_t>();
    auto n=r.count(24,sizeof(std::pair<int,sd::Tensor<float>>));c.c_image_embeds.reserve(n);
    for(size_t i=0;i<n;++i){int index=int32_t(r.u32());c.c_image_embeds.emplace_back(index,r.tensor<float>());}
    c.c_ref_images=r.tensors<float>();c.c_ref_audios=r.tensors<float>();
    n=r.count(16,sizeof(MiniMaxH3ReferenceBlock));c.c_reference_blocks.reserve(n);
    for(size_t i=0;i<n;++i){
        MiniMaxH3ReferenceBlock x;auto kind=r.u32();require(kind<=3);x.kind=MiniMaxH3ReferenceKind(kind);
        x.video_index=int32_t(r.u32());x.audio_index=int32_t(r.u32());x.frame_index=int32_t(r.u32());c.c_reference_blocks.push_back(x);
    }
    c.extra_c_crossattns=r.tensors<float>();require(r.remaining==0);return c;
}
std::wstring hex(const Digest& d) {
    constexpr wchar_t h[]=L"0123456789abcdef";std::wstring s;
    for(auto c:d){s+=h[c>>4];s+=h[c&15];}return s;
}
fs::path path_for(const Digest& k){return config.dir/(hex(k)+L".cond");}
uint64_t allocation_budget() {
    MEMORYSTATUSEX m{};m.dwLength=sizeof(m);require(GlobalMemoryStatusEx(&m));
    // config.budget was computed at worker load with a full 2 GiB reserve and
    // 1 GiB workspace margin. Re-applying that reserve after the model has
    // loaded can collapse the allowance to zero under normal resident memory
    // pressure and misclassify valid cache entries as corrupt. Keep only a
    // small live guard here and cap by the configured load-time budget.
    constexpr uint64_t live_reserve=256ull<<20;
    const uint64_t live=std::min(m.ullAvailPhys,m.ullAvailPageFile);
    const uint64_t head=live>live_reserve?live-live_reserve:0;
    return std::min(config.budget,head);
}
void publish(const fs::path& dest,const Digest& k,const SDCondition& condition) {
    fs::create_directories(dest.parent_path());
    auto tmp=dest;tmp+=L"."+std::to_wstring(GetCurrentProcessId())+L"."+std::to_wstring(++sequence)+L".tmp";
    HANDLE f=CreateFileW(tmp.c_str(),GENERIC_WRITE,0,nullptr,CREATE_NEW,FILE_ATTRIBUTE_NORMAL,nullptr);
    require(f!=INVALID_HANDLE_VALUE);
    try {
        if(const char* hold=std::getenv("BEELLAMA_MEDIA_TEST_HOLD_CACHE_TMP_MS");hold&&*hold) {
            const int ms=std::atoi(hold);
            if(ms>0)Sleep((DWORD)ms);
        }
        // Fixed header is patched only after streaming the payload.
        uint8_t header[84]{};std::memcpy(header,magic,8);header[8]=1;std::memcpy(header+12,k.data(),32);
        write_all(f,header,sizeof(header));
        Writer w(f);encode(w,condition);auto sum=w.hash.finish();
        for(int i=0;i<8;++i)header[44+i]=uint8_t(w.size>>(8*i));
        std::memcpy(header+52,sum.data(),32);
        LARGE_INTEGER zero{};require(SetFilePointerEx(f,zero,nullptr,FILE_BEGIN));
        write_all(f,header,sizeof(header));require(FlushFileBuffers(f));CloseHandle(f);f=INVALID_HANDLE_VALUE;
        require(MoveFileExW(tmp.c_str(),dest.c_str(),MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH));
    } catch(...) {
        if(f!=INVALID_HANDLE_VALUE)CloseHandle(f);
        DeleteFileW(tmp.c_str());throw;
    }
}
}
void remove_stale_temp_entries(const fs::path& dir) {
    std::error_code ec;
    if(!fs::is_directory(dir,ec))return;
    for(const auto& entry:fs::directory_iterator(dir,ec)) {
        if(ec)break;
        if(!entry.is_regular_file(ec))continue;
        const auto name=entry.path().filename().wstring();
        const auto marker=std::wstring(L".cond.");
        const auto at=name.rfind(marker);
        if(at==std::wstring::npos || name.size()<8 || name.compare(name.size()-4,4,L".tmp")!=0)continue;
        wchar_t* end=nullptr;
        const unsigned long pid=wcstoul(name.c_str()+at+marker.size(),&end,10);
        if(pid==0 || end==name.c_str()+at+marker.size() || *end!=L'.' || pid==GetCurrentProcessId())continue;
        bool alive=false;
        HANDLE h=OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION|SYNCHRONIZE,FALSE,DWORD(pid));
        if(h){alive=WaitForSingleObject(h,0)==WAIT_TIMEOUT;CloseHandle(h);}
        else if(GetLastError()==ERROR_INVALID_PARAMETER)alive=false;
        else alive=true;
        if(!alive)fs::remove(entry.path(),ec);
    }
}
void configure(const std::string& directory,const std::string& identity,uint64_t allocation_limit) {
    clear();if(directory.empty())return;
    auto p=fs::u8path(directory);require(p.is_absolute()&&!identity.empty()&&allocation_limit>0);
    remove_stale_temp_entries(p);
    config={std::move(p),identity,allocation_limit};
}
void clear(){config={};}
Counters counters(){return {hit.load(),miss.load(),writes.load(),errors.load(),ram_hit.load(),ram_miss.load()};}
std::string last_error(){std::lock_guard<std::mutex> lock(error_mutex);return last_error_text;}
void memory_hit(){++ram_hit;}
void memory_miss(){++ram_miss;}
bool lookup(const ConditionerParams& params,SDCondition& condition) {
    if(config.dir.empty())return false;
    uint64_t budget=0;
    std::string stage="key";
    try {
        auto k=key(params);auto path=path_for(k);
        stage="exists";
        if(!fs::exists(path)){++miss;return false;}
        stage="header";
        std::ifstream f(path,std::ios::binary|std::ios::ate);require(bool(f));
        auto end=f.tellg();require(end>=84);uint64_t extent=uint64_t(end)-84;f.seekg(0);
        Reader header{f,84,0};uint8_t m[8];header.raw(m,8);require(std::memcmp(m,magic,8)==0&&header.u32()==1);
        Digest stored{},sum{};header.raw(stored.data(),32);require(stored==k);
        require(header.u64()==extent);header.raw(sum.data(),32);require(header.remaining==0);
        // Verify the complete payload before allocating any tensor storage.
        stage="payload";
        Hash hash;std::vector<uint8_t> buf(block_size);uint64_t left=extent;
        while(left){size_t n=size_t(std::min<uint64_t>(left,buf.size()));f.read(reinterpret_cast<char*>(buf.data()),std::streamsize(n));require(bool(f));hash.add(buf.data(),n);left-=n;}
        require(hash.finish()==sum);f.clear();f.seekg(84);require(bool(f));
        stage="decode";
        budget=allocation_budget();
        Reader reader{f,extent,budget};auto decoded=decode(reader);require(!decoded.empty());
        condition=std::move(decoded);++hit;return true;
    } catch(const std::exception& e) {
        ++errors;++miss;
        std::string text="lookup stage="+stage+" budget="+std::to_string(budget)+" error="+e.what();
        set_last_error(text);
        std::fprintf(stderr,"conditioning store %s\n",text.c_str());
        return false;
    } catch(...) {
        ++errors;++miss;
        std::string text="lookup stage="+stage+" budget="+std::to_string(budget)+" error=unknown";
        set_last_error(text);
        std::fprintf(stderr,"conditioning store %s\n",text.c_str());
        return false;
    }
}
void save(const ConditionerParams& params,const SDCondition& condition) {
    if(config.dir.empty()||condition.empty())return;
    try {auto k=key(params);publish(path_for(k),k,condition);++writes;}
    catch(const std::exception& e) {
        ++errors;
        std::string text=std::string("save error=")+e.what();
        set_last_error(text);
        std::fprintf(stderr,"conditioning store %s\n",text.c_str());
    } catch(...) {
        ++errors;
        set_last_error("save error=unknown");
        std::fprintf(stderr,"conditioning store save error=unknown\n");
    }
}
}
