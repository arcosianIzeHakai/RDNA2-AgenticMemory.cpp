#include "llama-storage-standalone.h"
#include <algorithm>
#include <cstring>
#include <limits>

namespace llama_storage_standalone {
namespace {
constexpr unsigned char magic[8] = {'L','L','S','T','D','A','T','1'};
constexpr uint64_t footer_magic = 0x314b524d54534c4cull;
constexpr uint64_t limit = llama_storage_integrity::maximum_logical_bytes;
bool span(bytes b) { return b.data || b.size == 0; }
uint32_t get32(const unsigned char * p) { uint32_t n=0; for(unsigned i=0;i<4;++i)n|=uint32_t(p[i])<<(8*i); return n; }
uint64_t get64(const unsigned char * p) { uint64_t n=0; for(unsigned i=0;i<8;++i)n|=uint64_t(p[i])<<(8*i); return n; }
void put32(unsigned char * p,uint32_t n) { for(unsigned i=0;i<4;++i)p[i]=static_cast<unsigned char>(n>>(8*i)); }
void put64(unsigned char * p,uint64_t n) { for(unsigned i=0;i<8;++i)p[i]=static_cast<unsigned char>(n>>(8*i)); }
bool zero(const unsigned char * p,size_t n) { for(size_t i=0;i<n;++i)if(p[i])return false; return true; }
bool add(uint64_t a,uint64_t b,uint64_t & out) { if(a>UINT64_MAX-b)return false; out=a+b; return true; }
bool round_up(uint64_t a,uint64_t n,uint64_t & out) { uint64_t t; if(!n || !add(a,n-1,t))return false; out=t/n*n; return true; }
bool geometry(frame_descriptor & d) {
    const uint64_t a=d.alignment_bytes,c=d.chunk_bytes;
    if(a<512 || a>65536 || (a&(a-1)) || c<65536 || c>64ull*1024*1024 || (c&(c-1)) || c%a ||
       d.logical_bytes<header_bytes || d.logical_bytes>limit)return false;
    const uint64_t leaves=d.logical_bytes/c+(d.logical_bytes%c!=0);
    if(d.leaf_count!=leaves || leaves>UINT64_MAX/32)return false;
    uint64_t table_padded,end;
    d.table_bytes=leaves*32;
    if(!round_up(d.logical_bytes,a,d.table_offset) || !round_up(d.table_bytes,a,table_padded) ||
       !add(d.table_offset,table_padded,d.footer_offset) || !add(d.footer_offset,a,end) ||
       end>limit || end!=d.physical_bytes)return false;
    return true;
}
bool same(const frame_descriptor & a,const frame_descriptor & b) {
    return a.alignment_bytes==b.alignment_bytes && a.logical_bytes==b.logical_bytes && a.physical_bytes==b.physical_bytes &&
        a.chunk_bytes==b.chunk_bytes && a.leaf_count==b.leaf_count && a.table_offset==b.table_offset &&
        a.table_bytes==b.table_bytes && a.footer_offset==b.footer_offset &&
        llama_storage_integrity::constant_time_equal(a.root,b.root);
}
struct table_source { bytes table; };
bool read_digest(void * p,uint64_t i,digest32 & out) noexcept {
    const auto & b=static_cast<table_source *>(p)->table;
    if(i>=b.size/32)return false;
    std::memcpy(out.data(),b.data+size_t(i)*32,32); return true;
}
} // namespace
classification classify(bytes b) noexcept {
    if(!span(b) || b.size<8)return classification::invalid;
    if(std::memcmp(b.data,magic,8)==0)return classification::standalone_v1;
    const uint32_t m=get32(b.data),v=get32(b.data+4);
    if(m==0x6767736eu && v==11)return classification::legacy_full_v11;
    if(m==0x67677371u && v==4)return classification::legacy_sequence_v4;
    return classification::invalid;
}
bool valid_header(const header & h) noexcept {
    const auto k=static_cast<uint32_t>(h.type);
    if(k<1 || k>4 || h.logical_bytes<header_bytes || h.logical_bytes>limit)return false;
    uint64_t next=header_bytes;
    for(size_t i=0;i<h.views.size();++i) {
        const auto & v=h.views[i];
        const bool allowed=h.type==kind::legacy_backup ? i==4 : (i==0 || h.type==kind::slot && i<4);
        if(!allowed && (v.offset || v.length))return false;
        if(!v.length) { if(v.offset)return false; continue; }
        if(!allowed || v.offset!=next || !add(next,v.length,next) || next>h.logical_bytes)return false;
    }
    const size_t required=h.type==kind::legacy_backup ? 4 : 0;
    return h.views[required].length!=0 && next==h.logical_bytes;
}
status encode_header(const header & h,std::array<unsigned char,header_bytes> & out) noexcept {
    out.fill(0); if(!valid_header(h))return status::invalid;
    std::memcpy(out.data(),magic,8); put32(out.data()+8,1); put32(out.data()+12,static_cast<uint32_t>(h.type));
    put32(out.data()+16,header_bytes); std::memcpy(out.data()+24,h.name_space.data(),16); std::memcpy(out.data()+40,h.nonce.data(),16);
    put64(out.data()+56,h.logical_bytes);
    for(size_t i=0;i<5;++i){put64(out.data()+64+i*16,h.views[i].offset);put64(out.data()+72+i*16,h.views[i].length);}
    return status::ok;
}
status decode_header(bytes b,header & out) noexcept {
    out={}; if(!span(b))return status::invalid; if(b.size<header_bytes)return status::truncated;
    if(classify(b)!=classification::standalone_v1 || get32(b.data+8)!=1 || get32(b.data+16)!=header_bytes ||
       get32(b.data+20)!=0 || !zero(b.data+144,112))return status::invalid;
    header h;h.type=static_cast<kind>(get32(b.data+12));h.logical_bytes=get64(b.data+56);
    std::memcpy(h.name_space.data(),b.data+24,16);std::memcpy(h.nonce.data(),b.data+40,16);
    for(size_t i=0;i<5;++i)h.views[i]={get64(b.data+64+i*16),get64(b.data+72+i*16)};
    if(!valid_header(h))return status::invalid;out=h;return status::ok;
}
status parse_footer(bytes b,uint64_t actual,frame_descriptor & out) noexcept {
    out={};if(!span(b) || b.size<512 || b.size>65536 || (b.size&(b.size-1)))return status::invalid;
    if(get64(b.data)!=footer_magic || get64(b.data+8)!=1 || !zero(b.data+96,b.size-96))return status::invalid;
    frame_descriptor d;d.alignment_bytes=static_cast<uint32_t>(b.size);d.logical_bytes=get64(b.data+16);d.chunk_bytes=get64(b.data+24);
    d.leaf_count=get64(b.data+32);d.physical_bytes=get64(b.data+56);std::memcpy(d.root.data(),b.data+64,32);
    if(d.physical_bytes!=actual || !geometry(d) || get64(b.data+40)!=d.table_offset || get64(b.data+48)!=d.table_bytes)return status::invalid;
    out=d;return status::ok;
}
status discover_footer(bytes b,uint64_t actual,frame_descriptor & out) noexcept {
    out={};if(!span(b) || actual>limit || b.size!=std::min<uint64_t>(actual,maximum_footer_bytes))return status::invalid;
    bool found=false;frame_descriptor candidate;
    for(size_t a=512;a<=maximum_footer_bytes && a<=b.size;a*=2) {
        frame_descriptor d;if(parse_footer({b.data+b.size-a,a},actual,d)==status::ok) {
            if(found)return status::invalid;candidate=d;found=true;
        }
    }
    if(!found)return status::invalid;out=candidate;return status::ok;
}
status verify_metadata(const frame_descriptor & wanted,bytes b,const llama_storage::workspace_ticket & ticket,self_checked_descriptor & out) noexcept {
    out={};frame_descriptor checked=wanted;
    if(!geometry(checked) || !same(checked,wanted) || !span(b) || b.size!=wanted.physical_bytes-wanted.table_offset ||
       !ticket || ticket.bytes()<b.size)return status::invalid;
    const size_t footer_at=static_cast<size_t>(wanted.footer_offset-wanted.table_offset);
    frame_descriptor actual;
    if(parse_footer({b.data+footer_at,wanted.alignment_bytes},wanted.physical_bytes,actual)!=status::ok || !same(actual,wanted) ||
       !zero(b.data+size_t(wanted.table_bytes),footer_at-size_t(wanted.table_bytes)))return status::invalid;
    table_source source{{b.data,size_t(wanted.table_bytes)}};
    llama_storage_integrity::specification spec;spec.logical_bytes=wanted.logical_bytes;spec.chunk_bytes=wanted.chunk_bytes;
    const llama_storage_integrity::digest_source digests{wanted.leaf_count,read_digest,&source,&ticket};
    const auto code=llama_storage_integrity::verify_leaf_table(spec,digests,wanted.root,llama_storage::shared_workspace());
    if(code!=llama_storage_integrity::status::ok)return code==llama_storage_integrity::status::integrity_mismatch ? status::integrity_mismatch : status::resource_failure;
    out.value_=wanted;out.valid_=true;return status::ok;
}
} // namespace llama_storage_standalone
