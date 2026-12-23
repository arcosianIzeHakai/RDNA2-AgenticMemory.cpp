// Memory-only format/component tests: no file access, model, GPU or publication.
#include "llama-storage-standalone.h"
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
using namespace llama_storage_standalone;
static unsigned checks=0;
#define CHECK(x) do {++checks;if(!(x)){std::fprintf(stderr,"line %d: %s\n",__LINE__,#x);throw std::runtime_error("check failed");}}while(0)
static bytes view(const std::vector<unsigned char> & b){return {b.data(),b.size()};}
static void put32(unsigned char * p,uint32_t n){for(unsigned i=0;i<4;++i)p[i]=static_cast<unsigned char>(n>>(8*i));}
static void put64(unsigned char * p,uint64_t n){for(unsigned i=0;i<8;++i)p[i]=static_cast<unsigned char>(n>>(8*i));}
static bool digest(void * p,uint64_t i,digest32 & out) noexcept {
    if(i)return false;out=*static_cast<digest32 *>(p);return true;
}
int main(){try {
    header h;h.logical_bytes=header_bytes+19;h.views[0]={header_bytes,19};h.name_space[0]=3;h.nonce[0]=7;
    std::array<unsigned char,header_bytes> encoded{};CHECK(encode_header(h,encoded)==status::ok);
    header decoded;CHECK(decode_header({encoded.data(),encoded.size()},decoded)==status::ok);
    CHECK(decoded.logical_bytes==h.logical_bytes && decoded.views[0].length==19 && decoded.nonce==h.nonce);
    CHECK(classify({encoded.data(),encoded.size()})==classification::standalone_v1);
    for(size_t n=0;n<header_bytes;++n){CHECK(decode_header({encoded.data(),n},decoded)==status::truncated);}
    for(size_t i=144;i<header_bytes;++i){auto bad=encoded;bad[i]=1;CHECK(decode_header({bad.data(),bad.size()},decoded)==status::invalid);}
    for(size_t i: {size_t(8),size_t(16),size_t(20)}){auto bad=encoded;bad[i]=0xff;CHECK(decode_header({bad.data(),bad.size()},decoded)==status::invalid);}
    CHECK(classify({nullptr,8})==classification::invalid);
    unsigned char legacy[8]{};put32(legacy,0x6767736e);put32(legacy+4,11);
    CHECK(classify({legacy,8})==classification::legacy_full_v11);legacy[4]=10;CHECK(classify({legacy,8})==classification::invalid);
    put32(legacy,0x67677371);put32(legacy+4,4);CHECK(classify({legacy,8})==classification::legacy_sequence_v4);
    legacy[4]=3;CHECK(classify({legacy,8})==classification::invalid);
    for(size_t i=0;i<8;++i){auto bad=encoded;bad[i]^=0x80;CHECK(classify({bad.data(),bad.size()})==classification::invalid);}
    h.views[0]={UINT64_MAX-8,19};CHECK(!valid_header(h));
    h.views[0]={header_bytes,UINT64_MAX};CHECK(!valid_header(h));
    h.views[0]={header_bytes+1,18};CHECK(!valid_header(h));
    h.views[0]={header_bytes,19};h.views[1]={header_bytes+19,1};CHECK(!valid_header(h));
    h.views[1]={};h.type=kind::slot;h.views[1]={header_bytes+19,2};h.logical_bytes+=2;CHECK(valid_header(h));
    h.views[2]={header_bytes+20,1};CHECK(!valid_header(h));h.views[2]={};
    h.type=kind::legacy_backup;h.views[0]={};h.views[1]={};h.views[4]={header_bytes,21};CHECK(valid_header(h));
    h.type=static_cast<kind>(5);CHECK(!valid_header(h));

    // One arbitrary leaf digest tests METADATA consistency, not payload validity.
    auto ticket=llama_storage::shared_workspace().try_acquire(4096);CHECK(bool(ticket));
    digest32 leaf{};leaf[0]=19;llama_storage_integrity::specification spec;spec.logical_bytes=275;spec.chunk_bytes=65536;
    llama_storage_integrity::digest_source source{1,digest,&leaf,&ticket};digest32 root{};
    CHECK(llama_storage_integrity::root_from_leaf_digests(spec,source,llama_storage::shared_workspace(),root)==llama_storage_integrity::status::ok);
    std::vector<unsigned char> metadata(1024,0);std::memcpy(metadata.data(),leaf.data(),32);
    auto * f=metadata.data()+512;
    put64(f,0x314b524d54534c4cull);put64(f+8,1);put64(f+16,275);put64(f+24,65536);put64(f+32,1);
    put64(f+40,512);put64(f+48,32);put64(f+56,1536);std::memcpy(f+64,root.data(),32);
    frame_descriptor d;CHECK(parse_footer({f,512},1536,d)==status::ok);
    CHECK(d.table_offset==512 && d.footer_offset==1024 && d.table_bytes==32);
    self_checked_descriptor self;CHECK(!self.valid());
    CHECK(verify_metadata(d,view(metadata),ticket,self)==status::ok);CHECK(self.valid());
    CHECK(self.provenance()==trust::self_checked_user_file);
    std::vector<unsigned char> file(1536,0);std::memcpy(file.data()+512,metadata.data(),metadata.size());
    frame_descriptor found;CHECK(discover_footer(view(file),file.size(),found)==status::ok);
    CHECK(found.physical_bytes==1536 && found.root==root);
    for(size_t n=0;n<512;++n)CHECK(parse_footer({f,n},1536,found)!=status::ok);
    for(size_t n=0;n<file.size();++n)CHECK(discover_footer({file.data(),n},file.size(),found)!=status::ok);
    for(size_t i=96;i<512;++i){auto bad=metadata;bad[512+i]=1;CHECK(parse_footer({bad.data()+512,512},1536,found)!=status::ok);}
    for(size_t i: {size_t(0),size_t(8),size_t(23),size_t(24),size_t(32),size_t(40),size_t(48),size_t(56)}) {
        auto bad=metadata;bad[512+i]^=0x80;CHECK(parse_footer({bad.data()+512,512},1536,found)!=status::ok);
    }
    // 275 -> 403 retains one leaf and the same padded extents: geometry is
    // legitimately valid, but the Merkle root binds the original logical size.
    auto changed=metadata;changed[512+16]^=0x80;
    CHECK(parse_footer({changed.data()+512,512},1536,found)==status::ok);
    CHECK(found.logical_bytes==403 && found.physical_bytes==d.physical_bytes);
    CHECK(verify_metadata(found,view(changed),ticket,self)==status::integrity_mismatch);
    CHECK(!self.valid());
    auto bad=metadata;bad[0]^=1;CHECK(verify_metadata(d,view(bad),ticket,self)==status::integrity_mismatch);CHECK(!self.valid());
    bad=metadata;bad[32]=1;CHECK(verify_metadata(d,view(bad),ticket,self)==status::invalid);
    bad=metadata;bad[512+64]^=1;CHECK(verify_metadata(d,view(bad),ticket,self)==status::invalid);
    auto invalid=d;invalid.table_offset=UINT64_MAX;CHECK(verify_metadata(invalid,view(metadata),ticket,self)==status::invalid);
    invalid=d;invalid.logical_bytes=UINT64_MAX;CHECK(verify_metadata(invalid,view(metadata),ticket,self)==status::invalid);
    invalid=d;invalid.leaf_count=UINT64_MAX;CHECK(verify_metadata(invalid,view(metadata),ticket,self)==status::invalid);
    auto tiny=llama_storage::shared_workspace().try_acquire(1);CHECK(verify_metadata(d,view(metadata),tiny,self)==status::invalid);
    CHECK(parse_footer({nullptr,512},1536,found)==status::invalid);
    CHECK(discover_footer({nullptr,1536},1536,found)==status::invalid);
    CHECK(parse_footer({f,512},1535,found)==status::invalid);
    // Even after new-footer failure the prefix remains NEW, never legacy.
    std::memcpy(file.data(),encoded.data(),encoded.size());file.back()=1;
    CHECK(classify(view(file))==classification::standalone_v1);
    CHECK(discover_footer(view(file),file.size(),found)==status::invalid);
    CHECK(classify(view(file))!=classification::legacy_full_v11 && classify(view(file))!=classification::legacy_sequence_v4);
    std::puts("Standalone parser: metadata consistency only; payload/native publication not tested.");
    std::printf("PASS %u checks\n",checks);return 0;
}catch(const std::exception & e){std::fprintf(stderr,"FAIL: %s\n",e.what());return 1;}}
