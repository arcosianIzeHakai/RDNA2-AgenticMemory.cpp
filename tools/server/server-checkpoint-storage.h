#pragma once
// Private SCKP-v1 descriptor parser and direct final-model-state loader.
// Payload vectors are resident checkpoint state, not transfer/parser scratch.
#include "server-slot-sched.h"
#include "server-frozen-checkpoint-policy.h"
#include "../../src/llama-storage-workspace.h"
#include <cstdlib>
#include <array>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif

namespace server_checkpoint_storage {
constexpr uint32_t magic=0x504b4353,version=1;
struct range {uint64_t offset=0,bytes=0;};
struct descriptor {int64_t n_tokens=0;llama_pos pos_min=0,pos_max=0;std::array<range,3> payload;};
struct manifest {
    // Outlives its descriptor vector; caller can retain this ticket through
    // logical publication to cover final list/shared-object metadata too.
    llama_storage::workspace_ticket workspace;
    std::vector<descriptor> entries;
    uint64_t frame_offset=0,frame_bytes=0,payload_bytes=0;
    size_t prompt_tokens=0;
};
inline void require(bool ok,const char *message){if(!ok)throw std::runtime_error(message);}
inline uint64_t read_limit_env(const char * name, uint64_t fallback = 0ull) noexcept {
    const char * raw = std::getenv(name);
    if (!raw || !*raw) return fallback;
    uint64_t val = 0;
    for (const unsigned char * p = reinterpret_cast<const unsigned char *>(raw); *p; ++p) {
        if (*p < '0' || *p > '9') return fallback;
        const uint64_t digit = uint64_t(*p - '0');
        if (val > (UINT64_MAX - digit) / 10ull) return fallback;
        val = val * 10ull + digit;
    }
    return val;
}
inline bool resident_admit(uint64_t incoming) noexcept {
#if defined(_WIN32)
    const uint64_t ceiling = read_limit_env("LLAMA_RAM_CEILING_BYTES", 0ull);
    const uint64_t floor = read_limit_env("LLAMA_RAM_FLOOR_BYTES", 0ull);
    const uint64_t commit_floor = read_limit_env("LLAMA_COMMIT_FLOOR_BYTES", 0ull);
    MEMORYSTATUSEX memory={};memory.dwLength=sizeof(memory);
    PROCESS_MEMORY_COUNTERS process={};process.cb=sizeof(process);
    PERFORMANCE_INFORMATION commit={};commit.cb=sizeof(commit);
    if(!GlobalMemoryStatusEx(&memory) || !GetProcessMemoryInfo(GetCurrentProcess(),&process,sizeof(process)) ||
       !GetPerformanceInfo(&commit,sizeof(commit)) || commit.CommitLimit<commit.CommitTotal)return false;
    if(ceiling>0 && (process.WorkingSetSize>ceiling || incoming>ceiling-process.WorkingSetSize))return false;
    if(floor>0 && (memory.ullAvailPhys<floor || incoming>memory.ullAvailPhys-floor))return false;
    const uint64_t pages=commit.CommitLimit-commit.CommitTotal;
    if(commit.PageSize && pages>UINT64_MAX/commit.PageSize)return false;
    const uint64_t headroom=pages*uint64_t(commit.PageSize);
    return headroom>=commit_floor && incoming<=headroom-commit_floor;
#else
    (void)incoming;return true;
#endif
}
inline void check_abort(llama_storage_abort_callback abort,void *data){
    if(abort && abort(data))throw std::runtime_error("checkpoint restoration cancelled");
}

template<class Reader>
manifest scan(Reader &reader,uint64_t offset,uint64_t bytes,size_t prompt_tokens,llama_pos prompt_end,
        llama_storage_abort_callback abort=nullptr,void *abort_data=nullptr,bool exact_extent=true) {
    require(offset<=reader.logical_size() && bytes<=reader.logical_size()-offset,"checkpoint range exceeds authenticated generation");
    manifest result;result.frame_offset=offset;result.frame_bytes=bytes;result.prompt_tokens=prompt_tokens;if(!bytes)return result;
    const uint64_t end=offset+bytes;uint64_t cursor=offset;
    auto read=[&](auto &value){check_abort(abort,abort_data);require(sizeof(value)<=end-cursor,"truncated checkpoint descriptor");reader.read_at(cursor,&value,sizeof(value));cursor+=sizeof(value);};
    uint32_t found_magic=0,found_version=0,count=0;read(found_magic);read(found_version);read(count);
    constexpr uint64_t entry_min=sizeof(int64_t)+2*sizeof(llama_pos)+3*sizeof(uint64_t);
    require(found_magic==magic && found_version==version && count<=4096 && count<=(end-cursor)/entry_min,"invalid checkpoint envelope");
    // Includes list/shared-checkpoint nodes and the two separately allocated
    // CoW-vector control blocks, in addition to the descriptor/object itself.
    const uint64_t metadata=uint64_t(count)*(sizeof(descriptor)+sizeof(common_prompt_checkpoint)+512)+1024;
    result.workspace=llama_storage::shared_workspace().try_acquire(metadata);
    require(bool(result.workspace),"checkpoint descriptors exceed shared workspace");
    result.entries.reserve(count);
    for(uint32_t i=0;i<count;++i){
        descriptor entry;read(entry.n_tokens);read(entry.pos_min);read(entry.pos_max);
        for(auto &payload:entry.payload){
            read(payload.bytes);require(payload.bytes<=end-cursor,"checkpoint payload length exceeds frame");
            payload.offset=cursor;cursor+=payload.bytes;
            require(payload.bytes<=UINT64_MAX-result.payload_bytes,"checkpoint payload sum overflow");result.payload_bytes+=payload.bytes;
        }
        require(entry.n_tokens>0 && uint64_t(entry.n_tokens)<=prompt_tokens && entry.pos_min>=0 && entry.pos_max>=entry.pos_min &&
            entry.pos_max<prompt_end && entry.payload[0].bytes>0,"invalid checkpoint positions or empty target state");
        result.entries.push_back(entry);
    }
    require(!exact_extent || cursor==end,"checkpoint envelope has trailing bytes");result.frame_bytes=cursor-offset;return result;
}

// Explicit metadata-only counterpart of server_prompt_plan_reuse's CHECKPOINT
// branch. No common checkpoint with fake/empty state is constructed for ranking.
inline server_prompt_reuse_plan plan_reuse(const manifest &state,const server_tokens &saved,const server_tokens &requested,
        int32_t reuse_alignment,size_t retained_limit,const std::vector<size_t> &pinned_token_counts={}) {
    server_prompt_reuse_plan result;result.lexical_tokens=saved.get_common_prefix(requested);
    const int32_t alignment=std::max(1,reuse_alignment);const llama_pos p0=requested.pos_next(result.lexical_tokens);
    std::vector<size_t> checked_pins=pinned_token_counts;
    std::sort(checked_pins.begin(),checked_pins.end());
    require(std::adjacent_find(checked_pins.begin(),checked_pins.end())==checked_pins.end(),
            "duplicate required frozen checkpoint boundary");
    std::vector<size_t> pinned_indices;
    for(const size_t token_count:checked_pins){
        if(token_count>=state.prompt_tokens || token_count>result.lexical_tokens)continue;
        // New anchors after causal divergence belong to the new prompt.
        const auto found=std::find_if(state.entries.begin(),state.entries.end(),[&](const descriptor &entry){
            return entry.n_tokens>0 && uint64_t(entry.n_tokens)==token_count;
        });
        require(found!=state.entries.end(),"required frozen checkpoint boundary is absent from the saved snapshot");
        pinned_indices.push_back(size_t(found-state.entries.begin()));
    }
    std::vector<size_t> retained;
    require(server_frozen_checkpoint_policy::retain_indices(state.entries.size(),pinned_indices,retained_limit,retained),
            "required frozen checkpoint anchors exceed the retained checkpoint budget");
    for(const size_t i:retained){const auto &entry=state.entries[i];
        if(entry.n_tokens>0 && entry.n_tokens<=int64_t(result.lexical_tokens) && entry.n_tokens%alignment==0 &&
           entry.pos_max<=p0 && size_t(entry.n_tokens)>result.restorable_tokens){
            result.restorable_tokens=size_t(entry.n_tokens);result.reason=SERVER_PROMPT_REUSE_CHECKPOINT;
        }
    }
    return result;
}

template<class Reader,class=void> struct has_verified_visit : std::false_type {};
template<class Reader> struct has_verified_visit<Reader,std::void_t<decltype(
    std::declval<Reader&>().visit_verified(uint64_t{},uint64_t{},
        std::declval<const std::function<void(uint64_t,const unsigned char*,size_t)>&>()))>> : std::true_type {};

template<class Reader,class Admission>
std::list<std::shared_ptr<const common_prompt_checkpoint>> materialize(Reader &reader,const manifest &state,
        size_t retained_limit,Admission admit,llama_storage_abort_callback abort=nullptr,void *abort_data=nullptr,
        const std::vector<size_t> &pinned_token_counts={}) {
    static_assert(std::is_nothrow_move_constructible<common_prompt_checkpoint>::value,"final checkpoint buffers must move without payload copies");
    std::list<std::shared_ptr<const common_prompt_checkpoint>> prepared;
    std::vector<size_t> checked_pins=pinned_token_counts;
    std::sort(checked_pins.begin(),checked_pins.end());
    require(std::adjacent_find(checked_pins.begin(),checked_pins.end())==checked_pins.end(),
            "duplicate required frozen checkpoint boundary");
    std::vector<size_t> pinned_indices;
    for(const size_t token_count:checked_pins){
        if(token_count>=state.prompt_tokens)continue; // The full native state already covers this and every later layer.
        const auto found=std::find_if(state.entries.begin(),state.entries.end(),[&](const descriptor &entry){
            return entry.n_tokens>0 && uint64_t(entry.n_tokens)==token_count;
        });
        require(found!=state.entries.end(),"required frozen checkpoint boundary is absent from the saved snapshot");
        pinned_indices.push_back(size_t(found-state.entries.begin()));
    }
    std::vector<size_t> retained_indices;
    require(server_frozen_checkpoint_policy::retain_indices(
            state.entries.size(),pinned_indices,retained_limit,retained_indices),
            "required frozen checkpoint anchors exceed the retained checkpoint budget");
    auto fill=[&](auto &buffer,const range &payload){
        check_abort(abort,abort_data);require(payload.bytes<=SIZE_MAX-64,"checkpoint resident allocation overflow");
        if(!payload.bytes)return;
        require(admit(payload.bytes+64),"checkpoint model-state resident/available/commit admission refused");
        buffer.resize(size_t(payload.bytes)); // final owned storage; never a payload-sized transfer copy
        auto *destination=buffer.data();uint64_t done=0;
        auto check=[&]{
            check_abort(abort,abort_data);require(admit(0),"checkpoint model-state resource guard stopped restore");
        };
        if constexpr(has_verified_visit<Reader>::value){
            // Keep one range open so the engine can prefetch across leaf boundaries.
            // Borrowed authenticated bytes never outlive this synchronous callback.
            reader.visit_verified(payload.offset,payload.bytes,[&](uint64_t at,const unsigned char *source,size_t bytes){
                require(done<=payload.bytes && at==payload.offset+done && bytes<=payload.bytes-done && (source || !bytes),
                    "checkpoint verified visitor returned an invalid range");
                while(bytes){
                    check();const size_t count=std::min<size_t>(1024*1024,bytes);
                    std::memcpy(destination+size_t(done),source,count);done+=count;source+=count;bytes-=count;
                }
            });
            require(done==payload.bytes,"checkpoint verified visitor returned incomplete coverage");
        }else{
            while(done<payload.bytes){
                check();const size_t count=size_t(std::min<uint64_t>(1024*1024,payload.bytes-done));
                reader.read_at(payload.offset+done,destination+size_t(done),count);done+=count;
            }
        }
        check_abort(abort,abort_data);require(admit(0),"checkpoint model-state resource guard stopped restore");
    };
    for(const size_t i:retained_indices){
        const auto &entry=state.entries[i];common_prompt_checkpoint current;
        current.id_task=-1;current.n_tokens=entry.n_tokens;current.pos_min=entry.pos_min;current.pos_max=entry.pos_max;
        fill(current.data_tgt,entry.payload[0]);fill(current.data_dft,entry.payload[1]);fill(current.data_spec,entry.payload[2]);
        prepared.push_back(std::make_shared<const common_prompt_checkpoint>(std::move(current)));
    }
    return prepared;
}
}
