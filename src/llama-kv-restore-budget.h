#pragma once

// Private checked bound for the ordinary, empty, single-stream sequence
// restore planner. It changes no containers, wire format or publication rules.
#include "llama-kv-cache.h"
#include "llama-memory-restore.h"
#include <algorithm>
#include <set>

struct llama_ordinary_restore_budget {
    size_t persistent = 0;
    size_t placement = 0;
    size_t outer_headers = 0;
    size_t parser_phase = 0;
    size_t runs_phase = 0;
    size_t output_phase = 0;
    size_t fixed_parser = 0;
    size_t total = std::numeric_limits<size_t>::max();
    bool valid = false;
};

inline size_t llama_ordinary_restore_outer_headers(bool copies_sinfo_out) noexcept {
    llama_restore_metadata_size headers;
    headers.add(sizeof(std::vector<std::vector<uint32_t>>)+sizeof(std::vector<uint32_t>)+32);
    if(copies_sinfo_out)headers.add(sizeof(std::vector<llama_kv_cache::slot_info>)+sizeof(llama_kv_cache::slot_info)+32);
    return headers.bytes;
}

inline bool llama_ordinary_restore_mapping(
        const llama_kv_cache::slot_info *mapping, size_t cells) noexcept {
    return !mapping || (mapping->strm.size()==1 && mapping->idxs.size()==1 &&
        mapping->idxs[0].size()==cells && mapping->stage_slots.empty() &&
        mapping->group_stage_slots.empty());
}

inline llama_ordinary_restore_budget llama_ordinary_restore_budget_query(
        size_t cells, size_t capacity, size_t positions,
        bool has_ext, bool copies_sinfo_out) noexcept {
    llama_ordinary_restore_budget result;
    if(cells>capacity || capacity>UINT32_MAX ||
       (positions!=1 && positions!=GGML_MROPE_SECTIONS))return result;
    constexpr size_t padding=32;
    llama_restore_metadata_size persistent,placement,parser,runs,outputs,fixed;

    // used + seq_pos each create one tree node per new cell. Original logical
    // clones and the prepared holder keep their EXISTING separate reservations.
    persistent.tree_nodes(cells);persistent.tree_nodes(cells);
    persistent.add(capacity/64+(capacity%64!=0),sizeof(uint64_t));persistent.add(padding);

    // find_slot (or plain sinfo_in copy) owns this mapping through tensor reads.
    placement.add(cells,sizeof(uint32_t));placement.add(padding);
    placement.add(2*sizeof(llama_kv_cache::slot_info)); // caller + returned planner object
    placement.add(sizeof(std::vector<uint32_t>)+padding);
    placement.add(sizeof(uint32_t)+padding);

    // Actual llama_batch_allocr constructor containers, including MSVC's empty
    // std::set head allocations and vector<bool>'s word-rounded row storage.
    fixed.add(sizeof(llama_batch_allocr)+sizeof(llama_ubatch::data_t));
    fixed.add(128); // make_shared control/alignment, outside data_t itself
    fixed.nodes(1); // pinned MSVC unordered_map's empty list head
    fixed.add(16,sizeof(void*));fixed.add(padding); // initial eight-bucket iterator pair table
    fixed.add(LLAMA_MAX_SEQ,sizeof(std::set<llama_pos>)+padding);
    fixed.tree_nodes(LLAMA_MAX_SEQ);
    fixed.add(LLAMA_MAX_SEQ,sizeof(std::vector<bool>)+padding);
    fixed.add(LLAMA_MAX_SEQ,((LLAMA_MAX_SEQ+63)/64)*sizeof(uint64_t)+padding);
    fixed.add(LLAMA_MAX_SEQ,2*sizeof(int32_t)); // allocr + ubatch seq_idx
    fixed.add(2*padding);
    fixed.add(sizeof(llama_seq_id)+padding); // ubatch seq_id_unq
    fixed.add(6*padding); // empty-to-sized ubatch arrays and optional exts
    result.fixed_parser=fixed.bytes;
    parser.add(fixed.bytes);
    parser.add(cells,sizeof(llama_token)+positions*sizeof(llama_pos)+
        sizeof(int32_t)+sizeof(llama_seq_id*)+sizeof(int8_t));
    if(has_ext)parser.add(cells,sizeof(llama_kv_cell_ext));

    // state_read_data grows cell_run{uint32_t from,to} after ubatch/exts die.
    // Three capacities cover old+new buffers for pinned <=2x vector growth,
    // including sparse mirrored indices (one run per cell in the worst case).
    for(int overlap=0;overlap<3;++overlap)runs.add(cells,2*sizeof(uint32_t));
    runs.add(sizeof(std::vector<std::pair<uint32_t,uint32_t>>)+2*padding);

    // ubatch/ext/allocr are destroyed before state_read_data returns and these
    // result copies are allocated. Charge the larger phase, never omit either.
    outputs.add(cells,sizeof(uint32_t));outputs.add(padding);
    if(copies_sinfo_out){
        outputs.add(cells,sizeof(uint32_t));outputs.add(padding);
        outputs.add(sizeof(std::vector<uint32_t>)+sizeof(uint32_t)+2*padding);
    }
    result.persistent=persistent.bytes;result.placement=placement.bytes;
    result.outer_headers=llama_ordinary_restore_outer_headers(copies_sinfo_out);
    result.parser_phase=parser.bytes;result.runs_phase=runs.bytes;result.output_phase=outputs.bytes;
    llama_restore_metadata_size total;total.add(persistent.bytes);total.add(placement.bytes);
    total.add(result.outer_headers);total.add(std::max({parser.bytes,runs.bytes,outputs.bytes}));result.total=total.bytes;
    result.valid=result.total!=std::numeric_limits<size_t>::max();return result;
}
