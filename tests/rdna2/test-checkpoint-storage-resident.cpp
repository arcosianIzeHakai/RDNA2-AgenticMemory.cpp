// Native parser/model-state classification proof, not a storage benchmark.
// An immutable generated reader substitutes for the separately tested Merkle
// reader; no model, GPU, disk payload or installed application state is used.
#include "server-checkpoint-storage.h"
#include <cstdio>
#include <cstring>
#include <numeric>

namespace ck=server_checkpoint_storage;
static unsigned checks=0;
#define CHECK(x) do {++checks;if(!(x)){std::fprintf(stderr,"line %d: %s\n",__LINE__,#x);throw std::runtime_error("checkpoint resident test failed");}} while(0)
struct generated_reader {
    struct piece {uint64_t offset,bytes;std::vector<uint8_t> metadata;uint8_t fill;void *first_destination=nullptr;};
    std::vector<piece> pieces;uint64_t length=0,payload_read=0,metadata_read=0;
    template<class T> void word(T value){piece p{length,sizeof(T),std::vector<uint8_t>(sizeof(T)),0};std::memcpy(p.metadata.data(),&value,sizeof(T));pieces.push_back(std::move(p));length+=sizeof(T);}
    void payload(uint64_t bytes,uint8_t value){pieces.push_back({length,bytes,{},value});length+=bytes;}
    uint64_t logical_size() const{return length;}
    void read_at(uint64_t at,void *out,size_t bytes){
        CHECK(at<=length && bytes<=length-at);auto *dst=static_cast<uint8_t*>(out);
        while(bytes){const auto it=std::find_if(pieces.begin(),pieces.end(),[&](const piece&p){return at>=p.offset && at-p.offset<p.bytes;});
            CHECK(it!=pieces.end());const size_t count=size_t(std::min<uint64_t>(bytes,it->bytes-(at-it->offset)));
            if(it->metadata.empty()){if(at==it->offset && !it->first_destination)it->first_destination=dst;std::memset(dst,it->fill,count);payload_read+=count;}
            else {std::memcpy(dst,it->metadata.data()+size_t(at-it->offset),count);metadata_read+=count;}
            at+=count;dst+=count;bytes-=count;
        }
    }
};
static generated_reader fixture(uint64_t payload_bytes=104ull*1024*1024,uint64_t prefix_bytes=0){
    generated_reader r;if(prefix_bytes)r.payload(prefix_bytes,0xee);r.word(ck::magic);r.word(ck::version);r.word(uint32_t(2));
    for(int i=0;i<2;++i){r.word(int64_t(64*(i+1)));r.word(llama_pos(0));r.word(llama_pos(64*(i+1)-1));
        r.word(payload_bytes);r.payload(payload_bytes,i?0xa5:0x3c);r.word(uint64_t(0));r.word(uint64_t(0));}
    return r;
}
static generated_reader checkpoint_list_fixture(const std::vector<int64_t> & boundaries){
    generated_reader r;r.word(ck::magic);r.word(ck::version);r.word(uint32_t(boundaries.size()));uint8_t value=1;
    for(const int64_t boundary:boundaries){r.word(boundary);r.word(llama_pos(0));r.word(llama_pos(boundary-1));
        r.word(uint64_t(8));r.payload(8,value++);r.word(uint64_t(0));r.word(uint64_t(0));}
    return r;
}
struct generated_visitor_reader : generated_reader {
    size_t visits=0,payload_reads=0;uint64_t borrowed_bytes=0;
    enum fault_type {none,gap,short_range,overrun};fault_type fault=none;
    void read_at(uint64_t at,void *out,size_t bytes){
        for(const auto &piece:pieces)if(piece.metadata.empty() && at>=piece.offset && at-piece.offset<piece.bytes)++payload_reads;
        generated_reader::read_at(at,out,bytes);
    }
    void visit_verified(uint64_t at,uint64_t bytes,const std::function<void(uint64_t,const unsigned char*,size_t)> &consumer){
        ++visits;CHECK(at<=length && bytes<=length-at);
        std::vector<unsigned char> borrowed(size_t(std::min<uint64_t>(bytes,2*1024*1024+17)));
        if(fault==short_range && bytes)--bytes;
        while(bytes){const size_t count=size_t(std::min<uint64_t>(bytes,borrowed.size()));
            generated_reader::read_at(at,borrowed.data(),count);borrowed_bytes+=count;
            consumer(at+(fault==gap?1:0),borrowed.data(),count+(fault==overrun?size_t(bytes):0));
            std::fill(borrowed.begin(),borrowed.end(),0); // borrowed memory cannot be retained
            at+=count;bytes-=count;
        }
    }
};
int main(){
    try{
        auto &pool=llama_storage::shared_workspace();const auto baseline=pool.snapshot().reserved_bytes;
        {
            // Required old frozen-layer anchors survive retention pressure;
            // the newest ordinary checkpoints fill the remaining budget.
            auto reader=checkpoint_list_fixture({32,64,96,128,160,192});
            auto metadata=ck::scan(reader,0,reader.logical_size(),256,256);
            CHECK(metadata.prompt_tokens==256 && reader.payload_read==0);
            auto retained=ck::materialize(reader,metadata,3,ck::resident_admit,nullptr,nullptr,{32,512});
            CHECK(retained.size()==3 && reader.payload_read==24);
            auto it=retained.begin();CHECK((*it++)->n_tokens==32);CHECK((*it++)->n_tokens==160);CHECK((*it)->n_tokens==192);

            // Candidate ranking must use the exact same pinned-plus-newest
            // retention set as materialization, or it can reject a restorable
            // ancient frozen boundary before loading the selected snapshot.
            llama_tokens saved_ids(256);std::iota(saved_ids.begin(),saved_ids.end(),1);
            auto requested_ids=saved_ids;requested_ids[64]=9000;
            server_tokens saved_tokens(saved_ids,false),requested_tokens(requested_ids,false);
            const auto ranked=ck::plan_reuse(metadata,saved_tokens,requested_tokens,1,3,{32,512});
            CHECK(ranked.lexical_tokens==64 && ranked.restorable_tokens==32);
            const auto rewritten=ck::plan_reuse(metadata,saved_tokens,requested_tokens,1,3,{32,80,512});
            CHECK(rewritten.lexical_tokens==64 && rewritten.restorable_tokens==32);

            // An eligible required boundary absent from this snapshot is a
            // fail-closed metadata error before any checkpoint payload load.
            auto missing_reader=checkpoint_list_fixture({32,64,96,128,160,192});
            auto missing=ck::scan(missing_reader,0,missing_reader.logical_size(),256,256);
            bool rejected=false;
            try{auto unused=ck::materialize(missing_reader,missing,3,ck::resident_admit,nullptr,nullptr,{48});(void)unused;}
            catch(...){rejected=true;}
            CHECK(rejected && missing_reader.payload_read==0);

            // A layer added after this snapshot must not make an older
            // manifest fail validation or displace saved-range anchors.
            auto older_reader=checkpoint_list_fixture({32,64,96,128});
            auto older=ck::scan(older_reader,0,older_reader.logical_size(),128,128);
            auto older_retained=ck::materialize(older_reader,older,3,ck::resident_admit,nullptr,nullptr,{32,160,192});
            CHECK(older_retained.size()==3);
            auto old_it=older_retained.begin();CHECK((*old_it++)->n_tokens==32);CHECK((*old_it++)->n_tokens==96);CHECK((*old_it)->n_tokens==128);

            // The full prompt state itself satisfies an equal boundary; an
            // appendix checkpoint at the exact full-state token count is not required.
            auto full_reader=checkpoint_list_fixture({32,64});
            auto full=ck::scan(full_reader,0,full_reader.logical_size(),96,96);
            auto full_retained=ck::materialize(full_reader,full,3,ck::resident_admit,nullptr,nullptr,{96});
            CHECK(full_retained.size()==2);
            auto full_it=full_retained.begin();CHECK((*full_it++)->n_tokens==32);CHECK((*full_it)->n_tokens==64);
        }
        {
            // A ranked descriptor manifest can move to the winner and then
            // materialize without rescanning its nonzero-offset envelope.
            auto reader=fixture(4096,37);const uint64_t offset=37,bytes=reader.logical_size()-offset;
            auto scanned=ck::scan(reader,offset,bytes,512,512);
            const uint64_t metadata_read=reader.metadata_read,checkpoint_workspace=scanned.workspace.bytes();
            const uint64_t reserved=pool.snapshot().reserved_bytes;
            CHECK(metadata_read>0 && checkpoint_workspace>0 && reader.payload_read==0);
            auto selected=std::move(scanned);
            CHECK(selected.frame_offset==offset && selected.frame_bytes==bytes);
            CHECK(!scanned.workspace && selected.workspace.bytes()==checkpoint_workspace);
            auto prepared=ck::materialize(reader,selected,32,ck::resident_admit);
            CHECK(reader.metadata_read==metadata_read); // no second descriptor scan
            CHECK(reader.payload_read==selected.payload_bytes && prepared.size()==selected.entries.size());
            CHECK(pool.snapshot().reserved_bytes==reserved);
            std::vector<llama_storage::workspace_ticket> retained;
            retained.push_back(std::move(selected.workspace));
            CHECK(!selected.workspace && retained.front().bytes()==checkpoint_workspace);
            CHECK(pool.snapshot().reserved_bytes==reserved);
            retained.clear();
        }
        CHECK(pool.snapshot().reserved_bytes==baseline);
        {
            // Exhaust nearly the entire transfer budget WITHOUT allocating it.
            // Descriptor scratch fits; >192MiB final checkpoint state must still
            // use ordinary resident admission, not that transfer budget.
            auto occupied=pool.try_acquire(llama_storage::workspace_limit_bytes-baseline-1024*1024);CHECK(bool(occupied));
            auto reader=fixture();auto metadata=ck::scan(reader,0,reader.logical_size(),512,512);
            CHECK(metadata.entries.size()==2);CHECK(metadata.payload_bytes>llama_storage::workspace_limit_bytes);
            CHECK(reader.payload_read==0); // ranking did not materialize payload
            server_prompt prompt;llama_tokens tokens(512);std::iota(tokens.begin(),tokens.end(),1);prompt.tokens=server_tokens(tokens,false);
            auto prepared=ck::materialize(reader,metadata,32,ck::resident_admit);
            CHECK(prepared.size()==2);CHECK(reader.payload_read==metadata.payload_bytes);
            size_t index=0;auto payload_piece=reader.pieces.begin();
            for(const auto &entry:prepared){const uint8_t expected=index++?0xa5:0x3c;
                payload_piece=std::find_if(payload_piece,reader.pieces.end(),[](const generated_reader::piece &p){return p.metadata.empty();});
                CHECK(payload_piece!=reader.pieces.end() && entry->data_tgt.data()==payload_piece->first_destination);++payload_piece;
                CHECK(entry->data_tgt.size()==104ull*1024*1024);
                CHECK(std::all_of(entry->data_tgt.data(),entry->data_tgt.data()+entry->data_tgt.size(),[&](uint8_t v){return v==expected;}));}
            prompt.checkpoints=std::move(prepared);
            const auto old=prompt.checkpoints.front()->data_tgt.storage_id();
            for(size_t prefix:{size_t(0),size_t(63),size_t(64),size_t(65),size_t(127),size_t(128),size_t(511)}){
                auto edited=tokens;edited[prefix]=9000;server_tokens requested(edited,false);
                const auto ordinary=server_prompt_plan_reuse(prompt,requested,4,0,false);
                const auto ranked=ck::plan_reuse(metadata,prompt.tokens,requested,4,32);
                CHECK(ordinary.lexical_tokens==ranked.lexical_tokens && ordinary.restorable_tokens==ranked.restorable_tokens && ordinary.reason==ranked.reason);
            }
            unsigned abort_checks=0;const auto before=reader.payload_read;bool cancelled=false;
            try{auto unused=ck::materialize(reader,metadata,32,ck::resident_admit,
                [](void *p){return ++*static_cast<unsigned*>(p)>4;},&abort_checks);(void)unused;}catch(...){cancelled=true;}
            CHECK(cancelled && reader.payload_read>before && reader.payload_read-before<metadata.payload_bytes);
            CHECK(prompt.checkpoints.size()==2 && prompt.checkpoints.front()->data_tgt.storage_id()==old);
            unsigned allocations=0;bool refused=false;
            try{auto unused=ck::materialize(reader,metadata,32,[&](uint64_t incoming){return !incoming || ++allocations<2;});(void)unused;}catch(...){refused=true;}
            CHECK(refused && allocations==2);CHECK(prompt.checkpoints.front()->data_tgt.storage_id()==old);
            CHECK(pool.snapshot().reserved_bytes<=llama_storage::workspace_limit_bytes);
            auto broken=fixture();broken.length-=1;bool rejected=false;
            try{auto unused=ck::scan(broken,0,broken.logical_size(),512,512);(void)unused;}catch(...){rejected=true;}
            CHECK(rejected && broken.payload_read==0);
        }
        CHECK(pool.snapshot().reserved_bytes==baseline);
        {
            generated_visitor_reader reader;static_cast<generated_reader&>(reader)=fixture(3*1024*1024+29);
            auto metadata=ck::scan(reader,0,reader.logical_size(),512,512);CHECK(reader.visits==0 && reader.payload_reads==0);
            auto prepared=ck::materialize(reader,metadata,32,ck::resident_admit);
            CHECK(reader.visits==2 && reader.payload_reads==0 && reader.borrowed_bytes==metadata.payload_bytes);
            unsigned index=0;for(const auto &entry:prepared){const uint8_t value=index++?0xa5:0x3c;
                CHECK(std::all_of(entry->data_tgt.data(),entry->data_tgt.data()+entry->data_tgt.size(),[&](uint8_t b){return b==value;}));}
            const auto old=prepared.front()->data_tgt.storage_id();
            unsigned checks_seen=0;uint64_t copied_before=reader.borrowed_bytes;bool cancelled=false;
            try{auto unused=ck::materialize(reader,metadata,32,ck::resident_admit,
                [](void *p){return ++*static_cast<unsigned*>(p)>3;},&checks_seen);(void)unused;}catch(...){cancelled=true;}
            CHECK(cancelled && reader.borrowed_bytes>copied_before && prepared.front()->data_tgt.storage_id()==old);
            unsigned admissions=0;bool refused=false;
            try{auto unused=ck::materialize(reader,metadata,32,[&](uint64_t incoming){return incoming || ++admissions<2;});(void)unused;}catch(...){refused=true;}
            CHECK(refused && admissions==2 && prepared.front()->data_tgt.storage_id()==old);
            for(auto fault:{generated_visitor_reader::gap,generated_visitor_reader::short_range,generated_visitor_reader::overrun}){
                reader.fault=fault;bool rejected=false;
                try{auto unused=ck::materialize(reader,metadata,32,ck::resident_admit);(void)unused;}catch(...){rejected=true;}
                CHECK(rejected && prepared.front()->data_tgt.storage_id()==old);
            }
        }
        CHECK(pool.snapshot().reserved_bytes==baseline);
        std::printf("checkpoint resident model-state: %u checks, 208MiB payload, metadata-only ranking, abort/admission preservation PASS\n",checks);return 0;
    }catch(const std::exception &e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
