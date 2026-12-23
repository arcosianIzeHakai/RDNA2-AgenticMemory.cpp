// Focused CPU-only CNG/Merkle tests. No payload files, GPU or model contexts.
#include "llama-storage-integrity.h"
extern "C" {
#include "hash/sha256/sha256.h"
}
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
using namespace llama_storage_integrity;
static unsigned checks=0;
#define CHECK(x) do {++checks;if(!(x)){std::fprintf(stderr,"line %d: %s\n",__LINE__,#x);throw std::runtime_error("check failed");}}while(0)
static digest32 unhex(const char * hex) {
    digest32 d{};
    auto nibble=[](char c)->unsigned {if(c>='0'&&c<='9')return unsigned(c-'0');if(c>='a'&&c<='f')return unsigned(c-'a'+10);throw std::runtime_error("bad vector");};
    for(size_t i=0;i<32;++i)d[i]=static_cast<unsigned char>((nibble(hex[i*2])<<4)|nibble(hex[i*2+1]));
    return d;
}
static std::vector<unsigned char> payload(uint64_t size) {
    std::vector<unsigned char> bytes(static_cast<size_t>(size));
    for(size_t i=0;i<bytes.size();++i)bytes[i]=static_cast<unsigned char>((uint64_t(i)*17+11)%251);
    return bytes;
}
static bool read_digest(void * p,uint64_t i,digest32 & out) noexcept {
    auto & v=*static_cast<std::vector<digest32> *>(p);if(i>=v.size())return false;out=v[static_cast<size_t>(i)];return true;
}
static bool bad_read(void *,uint64_t,digest32 &) noexcept {return false;}
static bool always_abort(void *) {return true;}
struct completions {
    std::vector<digest32> digests;
    std::array<std::atomic<unsigned>,32> seen{};
    std::atomic<unsigned> count{0},successful{0};
    std::atomic<bool> bad{false};bool delay_first=false;
    explicit completions(size_t n):digests(n){for(auto & x:seen)x.store(0);}
};
static void completed(void * p,status code,uint64_t i,const digest32 * d) noexcept {
    auto & c=*static_cast<completions *>(p);
    if(c.delay_first && i==0)std::this_thread::sleep_for(std::chrono::milliseconds(20));
    if(i>=c.digests.size() || i>=c.seen.size()){c.bad.store(true);return;}
    if(c.seen[static_cast<size_t>(i)].fetch_add(1)!=0)c.bad.store(true);
    if(code==status::ok){if(!d)c.bad.store(true);else c.digests[static_cast<size_t>(i)]=*d;++c.successful;}
    else if(d)c.bad.store(true);
    ++c.count;
}
static borrowed_chunk chunk(const specification & s,const std::vector<unsigned char> & bytes,
    uint64_t i,const llama_storage::workspace_ticket & ticket) {
    const size_t offset=static_cast<size_t>(i*s.chunk_bytes);
    return {bytes.data()+offset,std::min<size_t>(static_cast<size_t>(s.chunk_bytes),bytes.size()-offset),i,offset,&ticket};
}
static void submit(builder & b,const borrowed_chunk & c,completions & done) {
    const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(5);
    for(;;){const status code=b.try_submit(c,completed,&done);if(code==status::ok)return;
        CHECK(code==status::backpressure);CHECK(std::chrono::steady_clock::now()<deadline);std::this_thread::sleep_for(std::chrono::milliseconds(1));}
}
static void vectors_and_parallel(llama_storage::workspace & w) {
    // Generated independently with Python hashlib SHA256 + recursive largest-
    // power-of-two split, explicit struct.pack('<...') encodings. Production
    // frontier/encoder is NOT used to produce these expected constants.
    const struct vector {uint64_t size;const char * root;} vectors[]={
        {0,"d50e13d9fc3646438cde847a5b92af2998b70ebff01cff64ffc69c1d80d2ef95"},
        {1,"64fe1a67c2b56d0614978df46b44ff104ff46d4afb26c3930071c438c4080cdf"},
        {65536,"698b26632cd092c6dab72340794a1ca6f2640e3a5bb8144928ae4d1be0a8ac4c"},
        {65537,"886f284eb8dbab5b367678f5a646afada751ba1f81be435aeed10356b9f2b8e0"},
        {131079,"bfbcfd322a2d1a1cbdb07fbc485dd3ad0dbbd577d6220d7fd46b0f687834771e"},
        {262163,"a95b0d2edbf865ed28719c56d985e94fc063dd8cb0ede68e18a81fd1f73b120e"},
        {393247,"a33e7b481ebcc797ae9db006330ccb6b49f88835cf597c9651c6373237483ad6"},
    };
    for(const auto & v:vectors) {
        const uint64_t baseline=w.snapshot().reserved_bytes;
        {
            auto storage=w.try_acquire(v.size+4096);CHECK(bool(storage));auto bytes=payload(v.size);
            specification s{1,1,65536,v.size};const digest32 expected=unhex(v.root);
            std::vector<digest32> leaves(static_cast<size_t>(leaf_count(s)));
            for(uint64_t i=0;i<leaf_count(s);++i)CHECK(hash_leaf(s,chunk(s,bytes,i,storage),w,leaves[static_cast<size_t>(i)])==status::ok);
            digest_source input{leaf_count(s),read_digest,&leaves,&storage};digest32 root;
            CHECK(root_from_leaf_digests(s,input,w,root)==status::ok);CHECK(constant_time_equal(root,expected));
            CHECK(verify_leaf_table(s,input,expected,w)==status::ok);
            for(uint32_t workers:{1u,2u,4u}) {
                options o;o.workers=workers;o.queue_limit=4;status code;auto b=builder::create(s,w,o,code);CHECK(b && code==status::ok);
                completions done(static_cast<size_t>(leaf_count(s)));done.delay_first=true;
                for(uint64_t i=0;i<leaf_count(s);++i)submit(*b,chunk(s,bytes,i,storage),done);
                const result r=b->finish();CHECK(r.code==status::ok);CHECK(r.leaf_count==leaf_count(s));CHECK(r.bytes_hashed==v.size);
                CHECK(constant_time_equal(r.root,expected));CHECK(!done.bad.load());CHECK(done.count==leaf_count(s));CHECK(done.successful==leaf_count(s));
                digest_source emitted{leaf_count(s),read_digest,&done.digests,&storage};CHECK(verify_leaf_table(s,emitted,expected,w)==status::ok);
                CHECK(b->finish().code==status::ok);
            }
            // Unknown-length stream must bind exactly the same final size/root.
            specification unknown=s;unknown.logical_bytes=streaming_unknown_size;status code;auto b=builder::create(unknown,w,{},code);CHECK(b && code==status::ok);
            completions done(static_cast<size_t>(leaf_count(s)));
            for(uint64_t i=0;i<leaf_count(s);++i)submit(*b,chunk(s,bytes,i,storage),done);
            const auto r=b->finish(v.size);CHECK(r.code==status::ok);CHECK(constant_time_equal(r.root,expected));
        }
        CHECK(w.snapshot().reserved_bytes==baseline);
    }
}
static void corruption_and_validation(llama_storage::workspace & w) {
    auto ticket=w.try_acquire(1024*1024);CHECK(bool(ticket));auto bytes=payload(131079);specification s{1,1,65536,bytes.size()};
    std::vector<digest32> leaves(3);for(uint64_t i=0;i<3;++i)CHECK(hash_leaf(s,chunk(s,bytes,i,ticket),w,leaves[i])==status::ok);
    digest_source input{3,read_digest,&leaves,&ticket};const auto expected=unhex("bfbcfd322a2d1a1cbdb07fbc485dd3ad0dbbd577d6220d7fd46b0f687834771e");
    for(size_t where:{size_t(0),size_t(16),size_t(31)}) {auto bad=expected;bad[where]^=1;CHECK(!constant_time_equal(bad,expected));CHECK(verify_leaf_table(s,input,bad,w)==status::integrity_mismatch);}
    auto original=leaves;leaves[1][7]^=1;CHECK(verify_leaf_table(s,input,expected,w)==status::integrity_mismatch);leaves=original;
    std::swap(leaves[0],leaves[1]);CHECK(verify_leaf_table(s,input,expected,w)==status::integrity_mismatch);leaves=original;
    leaves[1]=leaves[0];CHECK(verify_leaf_table(s,input,expected,w)==status::integrity_mismatch);leaves=original;
    auto different=s;--different.logical_bytes;CHECK(verify_leaf_table(different,input,expected,w)==status::integrity_mismatch);
    digest32 d;bytes[0]^=1;CHECK(hash_leaf(s,chunk(s,bytes,0,ticket),w,d)==status::ok);CHECK(!constant_time_equal(d,leaves[0]));bytes[0]^=1;
    auto c=chunk(s,bytes,0,ticket);++c.offset;CHECK(hash_leaf(s,c,w,d)==status::invalid_argument);c=chunk(s,bytes,0,ticket);--c.bytes;CHECK(hash_leaf(s,c,w,d)==status::invalid_argument);
    c=chunk(s,bytes,0,ticket);c.reservation=nullptr;CHECK(hash_leaf(s,c,w,d)==status::invalid_argument);
    auto bad_input=input;++bad_input.count;CHECK(root_from_leaf_digests(s,bad_input,w,d)==status::invalid_argument);
    bad_input=input;bad_input.read=bad_read;CHECK(root_from_leaf_digests(s,bad_input,w,d)==status::read_error);CHECK(d==digest32{});
    CHECK(root_from_leaf_digests(s,input,w,d,always_abort)==status::cancelled);CHECK(d==digest32{});
    CHECK(hash_leaf(s,chunk(s,bytes,0,ticket),w,d,always_abort)==status::cancelled);CHECK(d==digest32{});
    for(auto bad: {specification{0,1,65536,1},specification{1,2,65536,1},specification{1,1,0,1},specification{1,1,65537,1},specification{1,1,65536,maximum_logical_bytes+1},specification{1,1,65536,UINT64_MAX}})CHECK(!valid_specification(bad));
    CHECK(valid_specification({1,1,65536,maximum_logical_bytes}));
    CHECK(leaf_count({1,1,65536,maximum_logical_bytes})==(1ull<<47));
    // Geometry only. No multi-gigabyte allocation or I/O is required.
    specification empty{1,1,65536,0},empty_other{1,1,131072,0};digest_source none;digest32 a,b;
    CHECK(root_from_leaf_digests(empty,none,w,a)==status::ok);CHECK(root_from_leaf_digests(empty_other,none,w,b)==status::ok);CHECK(a!=b);
    // Merkle roots are deliberately not conventional raw-content SHA identities.
    CHECK(a!=unhex("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"));
}
static void lifecycle_and_limits(llama_storage::workspace & w) {
    auto ticket=w.try_acquire(1024*1024);CHECK(bool(ticket));auto bytes=payload(65536*3+17);specification s{1,1,65536,bytes.size()};status code;
    {
        options o;o.queue_limit=1;o.workers=1;auto b=builder::create(s,w,o,code);CHECK(b && code==status::ok);completions done(4);
        auto c=chunk(s,bytes,1,ticket);CHECK(b->try_submit(c,completed,&done)==status::invalid_argument);
        submit(*b,chunk(s,bytes,0,ticket),done);const auto r=b->finish();CHECK(r.code==status::incomplete);CHECK(r.root==digest32{});CHECK(done.count==1);CHECK(!done.bad);
        CHECK(b->try_submit(chunk(s,bytes,1,ticket),completed,&done)==status::closed);
    }
    {
        auto b=builder::create(s,w,{},code);CHECK(b && code==status::ok);completions done(4);
        for(uint64_t i=0;i<4;++i)submit(*b,chunk(s,bytes,i,ticket),done);
        b->cancel_and_drain();CHECK(done.count==4);CHECK(!done.bad);CHECK(b->finish().code==status::cancelled);CHECK(b->finish().root==digest32{});
    }
    for(uint64_t actual:{uint64_t(0),maximum_logical_bytes+1,UINT64_MAX}) {
        specification unknown=s;unknown.logical_bytes=streaming_unknown_size;auto b=builder::create(unknown,w,{},code);CHECK(bool(b));completions done(4);
        submit(*b,chunk(s,bytes,0,ticket),done);CHECK(b->finish(actual).code!=status::ok);
    }
    {
        specification unknown{1,1,65536,streaming_unknown_size};auto b=builder::create(unknown,w,{},code);CHECK(bool(b));completions done(2);
        borrowed_chunk partial{bytes.data(),17,0,0,&ticket};submit(*b,partial,done);
        CHECK(b->try_submit({bytes.data()+65536,65536,1,65536,&ticket},completed,&done)==status::invalid_argument);
        CHECK(b->finish(17).code==status::ok);
    }
    options abort;abort.abort=always_abort;CHECK(!builder::create(s,w,abort,code));CHECK(code==status::cancelled);
    options bad;bad.queue_limit=0;CHECK(!builder::create(s,w,bad,code));CHECK(code==status::invalid_argument);
    {
        const auto snap=w.snapshot();auto rest=w.try_acquire(snap.limit_bytes-snap.reserved_bytes);CHECK(bool(rest));
        CHECK(!builder::create(s,w,{},code));CHECK(code==status::out_of_memory);
        digest32 d;CHECK(hash_leaf(s,chunk(s,bytes,0,ticket),w,d)==status::out_of_memory);
    }
}
static void reusable_leaf_context(llama_storage::workspace & w) {
    const auto before=w.snapshot().reserved_bytes;
    {
        auto storage=w.try_acquire(1024*1024);CHECK(bool(storage));
        auto bytes=payload(131079);specification s{1,1,65536,bytes.size()};
        std::array<digest32,3> expected{};
        for(uint64_t i=0;i<3;++i)CHECK(hash_leaf(s,chunk(s,bytes,i,storage),w,expected[i])==status::ok);
        status code;auto hasher=leaf_hasher::create(s,w,code);CHECK(hasher && code==status::ok);
        const auto live=w.snapshot().reserved_bytes;
        for(uint64_t i:{2ull,0ull,1ull,2ull}){digest32 actual;CHECK(hasher->hash(chunk(s,bytes,i,storage),actual)==status::ok);
            CHECK(constant_time_equal(actual,expected[i]));CHECK(w.snapshot().reserved_bytes==live);}
        digest32 actual;actual.fill(0xff);auto invalid=chunk(s,bytes,0,storage);++invalid.offset;
        CHECK(hasher->hash(invalid,actual)==status::invalid_argument);CHECK(actual==digest32{});
        CHECK(hasher->hash(chunk(s,bytes,0,storage),actual,always_abort)==status::cancelled);CHECK(actual==digest32{});
        CHECK(hasher->hash(chunk(s,bytes,0,storage),actual,[](void*)->bool{throw std::runtime_error("abort");})==status::cancelled);
        CHECK(actual==digest32{});
        unsigned abort_calls=0;
        CHECK(hasher->hash(chunk(s,bytes,0,storage),actual,[](void * p)->bool{return ++*static_cast<unsigned*>(p)==3;},&abort_calls)==status::cancelled);
        CHECK(abort_calls==3 && actual==digest32{});
        CHECK(hasher->hash(chunk(s,bytes,0,storage),actual)==status::ok);CHECK(constant_time_equal(actual,expected[0]));
        // Once created, the context needs no new workspace admission per leaf.
        {const auto snap=w.snapshot();auto rest=w.try_acquire(snap.limit_bytes-snap.reserved_bytes);CHECK(bool(rest));
            CHECK(!leaf_hasher::create(s,w,code));CHECK(code==status::out_of_memory);
            CHECK(hasher->hash(chunk(s,bytes,1,storage),actual)==status::ok);CHECK(constant_time_equal(actual,expected[1]));}
        CHECK(hasher->hash(chunk(s,bytes,2,storage),actual)==status::ok);CHECK(constant_time_equal(actual,expected[2]));
        hasher.reset();CHECK(w.snapshot().reserved_bytes==before+storage.bytes());
        auto bad=s;bad.logical_bytes=streaming_unknown_size;CHECK(!leaf_hasher::create(bad,w,code));CHECK(code==status::invalid_argument);
    }
    CHECK(w.snapshot().reserved_bytes==before);
}
static void raw_sha_compatibility(llama_storage::workspace & w) {
    const auto before=w.snapshot().reserved_bytes;
    digest32 actual;
    CHECK(hash_raw(nullptr,0,w,actual)==status::ok);
    CHECK(actual==unhex("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"));
    CHECK(hash_raw("abc",3,w,actual)==status::ok);
    CHECK(actual==unhex("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
    {
        auto ticket=w.try_acquire(8*1024*1024);CHECK(bool(ticket));
        const auto bytes=payload(ticket.bytes());
        for (size_t count:{size_t(65535),size_t(65536),size_t(1024*1024+7),bytes.size()}) {
            sha256_t legacy;
            sha256_init(&legacy);
            sha256_update(&legacy,bytes.data(),count);
            digest32 expected;
            sha256_final(&legacy,expected.data());
            CHECK(hash_raw(bytes.data(),count,w,actual)==status::ok);
            CHECK(actual==expected);
            CHECK(w.snapshot().reserved_bytes==before+ticket.bytes());
        }
        unsigned calls=0;
        CHECK(hash_raw(bytes.data(),bytes.size(),w,actual,[](void * p)->bool {
            return ++*static_cast<unsigned *>(p)==3;
        },&calls)==status::cancelled);
        CHECK(calls==3 && actual==digest32{});
        CHECK(hash_raw(bytes.data(),bytes.size(),w,actual,[](void *)->bool {
            throw std::runtime_error("cancel");
        })==status::cancelled);
        CHECK(actual==digest32{});
    }
    actual.fill(255);
    CHECK(hash_raw(nullptr,1,w,actual)==status::invalid_argument);
    CHECK(actual==digest32{});
    CHECK(hash_raw("a",maximum_logical_bytes+1,w,actual)==status::invalid_argument);
    CHECK(actual==digest32{});
    CHECK(hash_raw("abc",3,w,actual,always_abort)==status::cancelled);
    CHECK(actual==digest32{});
    {
        const auto snapshot=w.snapshot();
        auto all=w.try_acquire(snapshot.limit_bytes-snapshot.reserved_bytes);CHECK(bool(all));
        CHECK(hash_raw("abc",3,w,actual)==status::out_of_memory);
        CHECK(actual==digest32{});
    }
    CHECK(w.snapshot().reserved_bytes==before);
}
int main() {
#if !defined(_WIN32)
    std::puts("CNG backend requires Windows; not a GPU test");return 77;
#else
    try {
        auto & w=llama_storage::shared_workspace();const auto before=w.snapshot().reserved_bytes;
        vectors_and_parallel(w);corruption_and_validation(w);lifecycle_and_limits(w);reusable_leaf_context(w);raw_sha_compatibility(w);
        CHECK(w.snapshot().reserved_bytes==before);CHECK(w.snapshot().peak_reserved_bytes<=llama_storage::workspace_limit_bytes);
        std::printf("storage integrity: %u focused CPU checks passed\n",checks);return 0;
    }catch(const std::exception & e){std::fprintf(stderr,"%s\n",e.what());return 1;}
#endif
}
