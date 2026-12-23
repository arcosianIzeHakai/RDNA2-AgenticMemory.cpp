#include "llama-storage-integrity.h"
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <chrono>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>
#include <thread>
#include <vector>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bcrypt.h>
#endif

namespace llama_storage_integrity {
namespace {
constexpr char domain[] = "LLAMA-STORAGE-INTEGRITY";
constexpr uint64_t provider_allowance = 4096;
constexpr uint64_t worker_stack_allowance = 1024 * 1024;
bool aborted(llama_storage_abort_callback cb, void * arg) noexcept {
    if (!cb) return false;
    try { return cb(arg); } catch (...) { return true; }
}
void le32(unsigned char * p, uint32_t n) noexcept { for (unsigned i=0;i<4;++i) p[i]=static_cast<unsigned char>(n>>(i*8)); }
void le64(unsigned char * p, uint64_t n) noexcept { for (unsigned i=0;i<8;++i) p[i]=static_cast<unsigned char>(n>>(i*8)); }
bool valid_chunk(const specification & s, const borrowed_chunk & c) noexcept {
    if (!valid_specification(s) || c.index>=leaf_count(s) || !c.data || !c.reservation ||
        !*c.reservation || c.reservation->bytes()<c.bytes) return false;
    // The index is bounded by the validated logical length before multiplication.
    const uint64_t offset=c.index*s.chunk_bytes;
    return c.offset==offset && c.bytes==std::min(s.chunk_bytes,s.logical_bytes-offset);
}
bool valid_builder_spec(const specification & s) noexcept {
    auto exact=s;if(exact.logical_bytes==streaming_unknown_size)exact.logical_bytes=0;
    return valid_specification(exact);
}
bool valid_builder_chunk(const specification & s,const borrowed_chunk & c) noexcept {
    if(s.logical_bytes!=streaming_unknown_size)return valid_chunk(s,c);
    if(!valid_builder_spec(s) || !c.data || !c.bytes || c.bytes>s.chunk_bytes || !c.reservation ||
        !*c.reservation || c.reservation->bytes()<c.bytes ||
        c.index>=maximum_logical_bytes/s.chunk_bytes+(maximum_logical_bytes%s.chunk_bytes!=0))return false;
    const uint64_t offset=c.index*s.chunk_bytes;
    return c.offset==offset && offset<=maximum_logical_bytes && c.bytes<=maximum_logical_bytes-offset;
}
class hash_context {
    llama_storage::workspace_ticket provider_memory, object_memory;
#if defined(_WIN32)
    BCRYPT_ALG_HANDLE algorithm=nullptr;
    BCRYPT_HASH_HANDLE hash=nullptr;
    std::vector<unsigned char> object;
#endif
public:
    hash_context()=default;
    hash_context(const hash_context &)=delete;
    hash_context & operator=(const hash_context &)=delete;
    ~hash_context() {
#if defined(_WIN32)
        if (hash) BCryptDestroyHash(hash);
        if (algorithm) BCryptCloseAlgorithmProvider(algorithm,0);
#endif
    }
    status open(llama_storage::workspace & workspace) noexcept {
#if defined(_WIN32)
        provider_memory=workspace.try_acquire(provider_allowance);
        if (!provider_memory) return status::out_of_memory;
        if (BCryptOpenAlgorithmProvider(&algorithm,BCRYPT_SHA256_ALGORITHM,nullptr,0)<0) return status::backend_error;
        ULONG length=0, got=0, digest=0;
        if (BCryptGetProperty(algorithm,BCRYPT_OBJECT_LENGTH,reinterpret_cast<PUCHAR>(&length),sizeof(length),&got,0)<0 ||
            got!=sizeof(length) || !length || length>1024*1024 ||
            BCryptGetProperty(algorithm,BCRYPT_HASH_LENGTH,reinterpret_cast<PUCHAR>(&digest),sizeof(digest),&got,0)<0 ||
            got!=sizeof(digest) || digest!=32) return status::backend_error;
        object_memory=workspace.try_acquire(length);
        if (!object_memory) return status::out_of_memory;
        try { object.resize(length); } catch (...) { return status::out_of_memory; }
        return status::ok;
#else
        (void)workspace; return status::unavailable;
#endif
    }
    bool begin_raw() noexcept {
#if defined(_WIN32)
        if (hash) { BCryptDestroyHash(hash); hash=nullptr; }
        return BCryptCreateHash(algorithm,&hash,object.data(),static_cast<ULONG>(object.size()),nullptr,0,0)>=0;
#else
        return false;
#endif
    }
    bool begin(unsigned char tag) noexcept {
#if defined(_WIN32)
        if (!begin_raw()) return false;
        unsigned char prefix[sizeof(domain)-1+5];
        std::memcpy(prefix,domain,sizeof(domain)-1); le32(prefix+sizeof(domain)-1,1); prefix[sizeof(prefix)-1]=tag;
        return update(prefix,sizeof(prefix));
#else
        (void)tag; return false;
#endif
    }
    bool update(const void * bytes, size_t size) noexcept {
#if defined(_WIN32)
        const auto * data=static_cast<const unsigned char *>(bytes);
        while (size) {
            const ULONG n=static_cast<ULONG>(std::min<size_t>(size,1024*1024));
            if (BCryptHashData(hash,const_cast<PUCHAR>(data),n,0)<0) return false;
            data+=n; size-=n;
        }
        return true;
#else
        (void)bytes; (void)size; return false;
#endif
    }
    bool end(digest32 & out) noexcept {
#if defined(_WIN32)
        const bool ok=hash && BCryptFinishHash(hash,out.data(),static_cast<ULONG>(out.size()),0)>=0;
        if (hash) { BCryptDestroyHash(hash); hash=nullptr; }
        if (!ok) out.fill(0);
        return ok;
#else
        out.fill(0); return false;
#endif
    }
};
status leaf(hash_context & ctx,const borrowed_chunk & c,digest32 & out,
    llama_storage_abort_callback cb,void * arg,const std::atomic<bool> * stop=nullptr) noexcept {
    out.fill(0);
    if ((stop && stop->load()) || aborted(cb,arg)) return status::cancelled;
    unsigned char header[24];le64(header,c.index);le64(header+8,c.offset);le64(header+16,c.bytes);
    if (!ctx.begin(0) || !ctx.update(header,sizeof(header))) return status::backend_error;
    const auto * bytes=static_cast<const unsigned char *>(c.data);size_t remaining=c.bytes;
    while (remaining) {
        if ((stop && stop->load()) || aborted(cb,arg)) return status::cancelled;
        const size_t n=std::min<size_t>(remaining,1024*1024);
        if (!ctx.update(bytes,n)) return status::backend_error;
        bytes+=n;remaining-=n;
    }
    return ctx.end(out)?status::ok:status::backend_error;
}
struct subtree { digest32 digest{};uint64_t first=0,count=0; };
bool node(hash_context & ctx,const subtree & l,const subtree & r,subtree & out) noexcept {
    if (!l.count || !r.count || l.first+l.count!=r.first) return false;
    unsigned char metadata[24];le64(metadata,l.first);le64(metadata+8,l.count);le64(metadata+16,r.count);
    out.first=l.first;out.count=l.count+r.count;
    return ctx.begin(1) && ctx.update(metadata,sizeof(metadata)) && ctx.update(l.digest.data(),32) &&
        ctx.update(r.digest.data(),32) && ctx.end(out.digest);
}
struct frontier {
    std::array<subtree,64> stack{};size_t size=0;uint64_t count=0;
    bool append(hash_context & ctx,const digest32 & d) noexcept {
        subtree current{d,count,1};
        while (size && stack[size-1].count==current.count) {
            subtree combined;
            if (!node(ctx,stack[size-1],current,combined)) return false;
            --size;current=combined;
        }
        if (size==stack.size()) return false;
        stack[size++]=current;++count;return true;
    }
    bool finish(hash_context & ctx,const specification & s,digest32 & out) noexcept {
        if (count!=leaf_count(s)) return false;
        subtree current;
        if (!size) { if (!ctx.begin(2) || !ctx.end(current.digest)) return false; }
        else {
            current=stack[size-1];
            for (size_t i=size-1;i>0;--i) {subtree combined;if(!node(ctx,stack[i-1],current,combined))return false;current=combined;}
        }
        unsigned char metadata[28];le32(metadata,s.algorithm);le64(metadata+4,s.chunk_bytes);le64(metadata+12,s.logical_bytes);le64(metadata+20,count);
        return ctx.begin(3) && ctx.update(metadata,sizeof(metadata)) && ctx.update(current.digest.data(),32) && ctx.end(out);
    }
};
} // namespace

bool valid_specification(const specification & s) noexcept {
    return s.version==1 && s.algorithm==1 && s.logical_bytes<=maximum_logical_bytes &&
        s.chunk_bytes>=minimum_chunk_bytes && s.chunk_bytes<=maximum_chunk_bytes && !(s.chunk_bytes&(s.chunk_bytes-1));
}
uint64_t leaf_count(const specification & s) noexcept {
    return valid_specification(s)?s.logical_bytes/s.chunk_bytes+(s.logical_bytes%s.chunk_bytes!=0):0;
}
bool constant_time_equal(const digest32 & a,const digest32 & b) noexcept {
    volatile unsigned char difference=0;
    for (size_t i=0;i<32;++i) difference=static_cast<unsigned char>(difference | (a[i]^b[i]));
    return difference==0;
}
status hash_raw(const void * data,size_t size,llama_storage::workspace & w,
    digest32 & out,llama_storage_abort_callback cb,void * arg) noexcept {
    out.fill(0);
    if ((!data && size) || size>maximum_logical_bytes) return status::invalid_argument;
    if (aborted(cb,arg)) return status::cancelled;
    auto memory=w.try_acquire(sizeof(hash_context));
    if (!memory) return status::out_of_memory;
    hash_context ctx;
    const status opened=ctx.open(w);
    if (opened!=status::ok) return opened;
    if (!ctx.begin_raw()) return status::backend_error;
    const auto * bytes=static_cast<const unsigned char *>(data);
    size_t remaining=size;
    while (remaining) {
        if (aborted(cb,arg)) return status::cancelled;
        const size_t count=std::min<size_t>(remaining,1024*1024);
        if (!ctx.update(bytes,count)) return status::backend_error;
        bytes+=count;
        remaining-=count;
    }
    if (!ctx.end(out)) return status::backend_error;
    if (aborted(cb,arg)) {out.fill(0);return status::cancelled;}
    return status::ok;
}
status hash_leaf(const specification & s,const borrowed_chunk & c,llama_storage::workspace & w,
    digest32 & out,llama_storage_abort_callback cb,void * arg) noexcept {
    out.fill(0);if(!valid_chunk(s,c))return status::invalid_argument;
    if(aborted(cb,arg))return status::cancelled;
    auto metadata=w.try_acquire(sizeof(hash_context));if(!metadata)return status::out_of_memory;
    hash_context ctx;const status opened=ctx.open(w);if(opened!=status::ok)return opened;
    const status code=leaf(ctx,c,out,cb,arg);
    if(code==status::ok && aborted(cb,arg)){out.fill(0);return status::cancelled;}
    return code;
}
struct leaf_hasher::implementation {
    // Ticket outlives the implementation, context/provider and object storage.
    llama_storage::workspace_ticket memory;
    specification spec;
    hash_context context;
    implementation(const specification & s,llama_storage::workspace_ticket ticket) noexcept:
        memory(std::move(ticket)),spec(s){}
};
leaf_hasher::leaf_hasher(std::unique_ptr<implementation> p) noexcept:impl(std::move(p)){}
leaf_hasher::~leaf_hasher()=default;
std::unique_ptr<leaf_hasher> leaf_hasher::create(const specification & s,llama_storage::workspace & w,status & code) noexcept {
    code=status::invalid_argument;if(!valid_specification(s))return nullptr;
    // Both heap objects and conservative allocator headers are reserved first.
    auto memory=w.try_acquire(sizeof(implementation)+sizeof(leaf_hasher)+128);
    if(!memory){code=status::out_of_memory;return nullptr;}
    try {
        std::unique_ptr<implementation> p(new implementation(s,std::move(memory)));
        code=p->context.open(w);if(code!=status::ok)return nullptr;
        std::unique_ptr<leaf_hasher> result(new leaf_hasher(std::move(p)));
        code=status::ok;return result;
    }catch(...){code=status::out_of_memory;return nullptr;}
}
status leaf_hasher::hash(const borrowed_chunk & c,digest32 & out,llama_storage_abort_callback cb,void * arg) noexcept {
    out.fill(0);if(!valid_chunk(impl->spec,c))return status::invalid_argument;
    if(aborted(cb,arg))return status::cancelled;
    const status code=leaf(impl->context,c,out,cb,arg);
    if(code!=status::ok || aborted(cb,arg)){out.fill(0);return code==status::ok?status::cancelled:code;}
    return status::ok;
}
status root_from_leaf_digests(const specification & s,const digest_source & input,llama_storage::workspace & w,
    digest32 & out,llama_storage_abort_callback cb,void * arg) noexcept {
    out.fill(0);
    if(!valid_specification(s) || input.count!=leaf_count(s) ||
        (input.count && (!input.read || !input.reservation || !*input.reservation || input.reservation->bytes()<32))) return status::invalid_argument;
    if(aborted(cb,arg))return status::cancelled;
    auto metadata=w.try_acquire(sizeof(frontier)+sizeof(hash_context));if(!metadata)return status::out_of_memory;
    hash_context ctx;const status opened=ctx.open(w);if(opened!=status::ok)return opened;
    frontier tree;
    for(uint64_t i=0;i<input.count;++i) {
        if(aborted(cb,arg))return status::cancelled;
        digest32 d;if(!input.read(input.user_data,i,d))return status::read_error;
        if(!tree.append(ctx,d))return status::backend_error;
    }
    if(!tree.finish(ctx,s,out))return status::backend_error;
    if(aborted(cb,arg)){out.fill(0);return status::cancelled;}
    return status::ok;
}
status verify_leaf_table(const specification & s,const digest_source & input,const digest32 & expected,
    llama_storage::workspace & w,llama_storage_abort_callback cb,void * arg) noexcept {
    digest32 actual;const status code=root_from_leaf_digests(s,input,w,actual,cb,arg);
    return code==status::ok?(constant_time_equal(actual,expected)?status::ok:status::integrity_mismatch):code;
}

struct builder::implementation {
    struct job {borrowed_chunk chunk{};leaf_completion completion=nullptr;void * user=nullptr;digest32 digest{};bool ready=false;};
    specification spec;options config;llama_storage::workspace & workspace;
    llama_storage::workspace_ticket memory,stacks;
    std::vector<job> jobs;
    std::vector<std::unique_ptr<hash_context>> contexts;
    std::vector<std::thread> workers;
    std::mutex mutex;std::condition_variable changed;
    std::atomic<bool> stop{false};bool closing=false,joined=false;
    std::atomic<uint64_t> leaf_work_ns{0};
    uint64_t submitted=0,claimed=0,reduced=0,callbacks=0,submitted_bytes=0;
    bool partial_submitted=false;
    status failure=status::ok;frontier tree;result final;
    implementation(const specification & s,llama_storage::workspace & w,const options & o):spec(s),config(o),workspace(w){}
    void worker(size_t worker_index) noexcept {
        auto & ctx=*contexts[worker_index];
        for(;;) {
            job local;uint64_t index=0;
            {
                std::unique_lock<std::mutex> lock(mutex);
                changed.wait(lock,[&]{return claimed<submitted || closing;});
                if(claimed==submitted && closing)return;
                index=claimed++;local=jobs[static_cast<size_t>(index%jobs.size())];
            }
            const auto leaf_start=std::chrono::steady_clock::now();
            digest32 d;status code=leaf(ctx,local.chunk,d,config.abort,config.abort_data,&stop);
            leaf_work_ns.fetch_add(uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-leaf_start).count()),std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> lock(mutex);
                if(code!=status::ok && failure==status::ok){failure=code;stop.store(true);}
                if(stop.load() && code==status::ok)code=status::cancelled;
                if(code==status::ok) {
                    auto & slot=jobs[static_cast<size_t>(index%jobs.size())];slot.digest=d;slot.ready=true;
                    while(reduced<submitted) {
                        auto & next=jobs[static_cast<size_t>(reduced%jobs.size())];if(!next.ready)break;
                        if(!tree.append(ctx,next.digest)){failure=status::backend_error;stop.store(true);code=status::backend_error;break;}
                        next.ready=false;++reduced;
                    }
                }
            }
            if(local.completion)local.completion(local.user,code,local.chunk.index,code==status::ok?&d:nullptr);
            {std::lock_guard<std::mutex> lock(mutex);++callbacks;}
            changed.notify_all();
        }
    }
    void drain(bool cancel) noexcept {
        {
            std::lock_guard<std::mutex> lock(mutex);closing=true;
            if(cancel && !joined){if(failure==status::ok)failure=status::cancelled;stop.store(true);}
        }
        changed.notify_all();
        for(auto & thread:workers)if(thread.joinable())thread.join();
        joined=true;
    }
};
builder::builder(std::unique_ptr<implementation> p) noexcept:impl(std::move(p)){}
builder::~builder(){cancel_and_drain();}
std::unique_ptr<builder> builder::create(const specification & s,llama_storage::workspace & w,const options & o,status & code) noexcept {
    code=status::invalid_argument;
    if(!valid_builder_spec(s) || !o.workers || o.workers>32 || !o.queue_limit || o.queue_limit>64 || o.workers>o.queue_limit)return nullptr;
    if(aborted(o.abort,o.abort_data)){code=status::cancelled;return nullptr;}
    const uint64_t bytes=4096ull*(o.workers+4)+sizeof(implementation)+sizeof(builder)+uint64_t(o.queue_limit)*sizeof(implementation::job)+
        uint64_t(o.workers)*(sizeof(hash_context)+sizeof(std::unique_ptr<hash_context>)+sizeof(std::thread));
    auto memory=w.try_acquire(bytes);auto stacks=w.try_acquire(uint64_t(o.workers)*worker_stack_allowance);
    if(!memory || !stacks){code=status::out_of_memory;return nullptr;}
    std::unique_ptr<implementation> p;
    try {
        p.reset(new implementation(s,w,o));p->memory=std::move(memory);p->stacks=std::move(stacks);
        p->jobs.resize(o.queue_limit);p->contexts.reserve(o.workers);p->workers.reserve(o.workers);
        for(uint32_t i=0;i<o.workers;++i){std::unique_ptr<hash_context>ctx(new hash_context);code=ctx->open(w);if(code!=status::ok)return nullptr;p->contexts.push_back(std::move(ctx));}
        // Allocate wrapper before starting workers so wrapper allocation failure
        // cannot destroy joinable threads during exception unwinding.
        std::unique_ptr<builder> wrapper(new builder(std::move(p)));
        try {for(uint32_t i=0;i<o.workers;++i)wrapper->impl->workers.emplace_back([ptr=wrapper->impl.get(),i]{ptr->worker(i);});}
        catch(...){wrapper->impl->drain(true);code=status::out_of_memory;return nullptr;}
        code=status::ok;return wrapper;
    }catch(...){code=status::out_of_memory;return nullptr;}
}
status builder::try_submit(const borrowed_chunk & c,leaf_completion completion,void * user) noexcept {
    if(!valid_builder_chunk(impl->spec,c))return status::invalid_argument;
    std::lock_guard<std::mutex> lock(impl->mutex);
    if(impl->closing)return status::closed;
    if(impl->failure!=status::ok)return impl->failure;
    if(c.index!=impl->submitted || impl->partial_submitted)return status::invalid_argument;
    if(impl->submitted-impl->reduced>=impl->jobs.size())return status::backpressure;
    auto & slot=impl->jobs[static_cast<size_t>(impl->submitted%impl->jobs.size())];
    slot={c,completion,user,{},false};++impl->submitted;impl->submitted_bytes+=c.bytes;
    impl->partial_submitted=c.bytes<impl->spec.chunk_bytes;
    impl->changed.notify_one();return status::ok;
}
result builder::finish() noexcept {
    return finish(impl->spec.logical_bytes);
}
result builder::finish(uint64_t actual_logical_bytes) noexcept {
    if(impl->joined)return impl->final;
    impl->drain(false);
    impl->final.code=impl->failure;
    if(impl->final.code==status::ok && aborted(impl->config.abort,impl->config.abort_data))impl->final.code=status::cancelled;
    auto actual=impl->spec;actual.logical_bytes=actual_logical_bytes;
    if(impl->final.code==status::ok && (!valid_specification(actual) ||
        (impl->spec.logical_bytes!=streaming_unknown_size && actual_logical_bytes!=impl->spec.logical_bytes)))impl->final.code=status::invalid_argument;
    if(impl->final.code==status::ok && (impl->submitted_bytes!=actual_logical_bytes || impl->submitted!=leaf_count(actual) || impl->reduced!=impl->submitted || impl->callbacks!=impl->submitted))impl->final.code=status::incomplete;
    if(impl->final.code==status::ok) {
        if(!impl->tree.finish(*impl->contexts[0],actual,impl->final.root))impl->final.code=status::backend_error;
        else {impl->final.leaf_count=impl->reduced;impl->final.bytes_hashed=actual_logical_bytes;}
    }
    if(impl->final.code==status::ok && aborted(impl->config.abort,impl->config.abort_data))impl->final.code=status::cancelled;
    if(impl->final.code!=status::ok)impl->final.root.fill(0);
    return impl->final;
}
void builder::cancel_and_drain() noexcept {
    if(impl && !impl->joined){impl->drain(true);impl->final={};impl->final.code=status::cancelled;}
}
uint64_t builder::leaf_work_wall_ns() const noexcept {return impl?impl->leaf_work_ns.load(std::memory_order_relaxed):0;}
} // namespace llama_storage_integrity
