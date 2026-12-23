#include "llama-kv-cache.h"
#include "llama-kv-cache-tail.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "llama-model.h"
#include "llama-io.h"
#include "ggml-cpu.h"
#include "llama-storage-workspace.h"
#include "llama-kv-restore-budget.h"
#include "../../vendor/hash/hash.h"

#include <cstring>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <functional>

// CPU-only metadata transaction proof; the storage acceptance tests separately
// exercise physical private writes, authenticated input and device draining.
static unsigned checks = 0;
static void check(bool value) {
    if (!value) { throw std::runtime_error("memory restore capability assertion failed"); }
    ++checks;
}

static void init_model(llama_model & model) {
    model.hparams = {};
    model.hparams.n_layer_all = 1;
    model.hparams.n_embd_head_k_full = 4;
    model.hparams.n_embd_head_v_full = 4;
    model.hparams.n_head_arr.fill(1);
    model.hparams.n_head_kv_arr.fill(1);
    model.hparams.indexer_head_size = 4;
    std::iota(model.hparams.kv_source_impl.begin(), model.hparams.kv_source_impl.end(), 0);
    model.layers.resize(1);
}

static void add(llama_kv_cache & kv, llama_seq_id seq_id, uint32_t count) {
    std::vector<llama_token> tokens(count, 1);
    std::vector<llama_pos> positions(count);
    std::vector<int32_t> counts(count, 1);
    std::vector<llama_seq_id *> ids(count, &seq_id);
    std::iota(positions.begin(), positions.end(), 0);
    llama_ubatch batch = {};
    batch.n_tokens = count; batch.n_seq_tokens = count;
    batch.n_seqs = batch.n_seqs_unq = batch.n_pos = 1;
    batch.token = tokens.data(); batch.pos = positions.data();
    batch.n_seq_id = counts.data(); batch.seq_id = ids.data(); batch.seq_id_unq = &seq_id;
    auto slots = kv.find_slot(batch, false);
    check(!slots.empty());
    kv.apply_ubatch(slots, batch);
}

struct writer : llama_io_write_i {
    std::vector<uint8_t> bytes;
    void write(const void * src, size_t size) override {
        const auto old = bytes.size(); bytes.resize(old + size);
        if (size) { std::memcpy(bytes.data() + old, src, size); }
    }
    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        const auto old = bytes.size(); bytes.resize(old + size);
        ggml_backend_tensor_get(tensor, bytes.data() + old, offset, size);
    }
    size_t n_bytes() override { return bytes.size(); }
};

// Golden digests are captured from the unchanged exporter before optimizing
// allocation/range scanning. Nonzero K rows distinguish physical gaps; V rows
// are explicitly zeroed. These tiny fixtures are not throughput measurements.
static void initialize_golden_k(llama_kv_cache &cache) {
    for (auto layer : cache.get_layer_ids()) {
        auto *tensor=cache.get_k_storage(layer);
        if(tensor->type==GGML_TYPE_F32){
            std::vector<float> values(ggml_nbytes(tensor)/sizeof(float));
            for(size_t i=0;i<values.size();++i)values[i]=float(i+1)*0.125f;
            ggml_backend_tensor_set(tensor,values.data(),0,ggml_nbytes(tensor));
        }else{
            check(tensor->type==GGML_TYPE_Q8_0 && ggml_nbytes(tensor)%34==0);
            std::vector<unsigned char> values(ggml_nbytes(tensor));
            for(size_t at=0;at<values.size();at+=34){values[at]=0;values[at+1]=0x3c;
                for(size_t q=0;q<32;++q)values[at+2+q]=static_cast<unsigned char>((at/34*17+q*3)%251);}
            ggml_backend_tensor_set(tensor,values.data(),0,values.size());
        }
    }
}
struct golden_wire {const char *name;size_t bytes;const char *sha256;};
// Captured from exporter SHA256 24f6794ba8c6c2c3557e3c737755e648f28646aed5cdc998f3a282a1807c29e1.
static constexpr golden_wire golden_wires[] = {
    {"empty",8,"7c9fa136d4413fa6173637e883b6998d32e1d675f88cddff9dcbcf331820f4b8"},
    {"contiguous_below_capacity",400,"7f111fd40abcaf0e7f439ad3b8c83d74928d9379e29d223d35a9205069e06c32"},
    {"missing_sequence",8,"7c9fa136d4413fa6173637e883b6998d32e1d675f88cddff9dcbcf331820f4b8"},
    {"full_capacity",1456,"828f46490f91d8d3f8350e48b87eac36e61fc841af64ec4859a615f86092e714"},
    {"leading_internal_and_trailing_gaps",312,"dbc22a266fa9767ab7b5afbe161b76db84bf34f9df33d5b0d34a1070b02b7376"},
    {"shared_memberships_all",368,"b0bc07fd41bcb2feed40fdb9c033d4d4bb58b437a6f63e5ba82aff366e152385"},
    {"shared_memberships_seq0",224,"8ead652997c25e8fe01a00a8fd6480947ef40d3fb4b4b9c3601d68e94d8c455e"},
    {"shared_memberships_seq1",312,"91ce1d98cde0dc620152fdf41ebc8f9b82716f08d588e52310a63c32fc3e6141"},
    {"standard_swa_selected",224,"179294a1c45cc6c5149282c4b3a1ff2f2e73cf146f8999f9162f0a51e08d3fb5"},
    {"standard_swa_all_unmasked",576,"2eba7cc44f71fccfc85cd283cecb945daedde3036c3e76279854000d2787caa5"},
    {"chunked_swa_selected",180,"2d26a73c109d81f2f48aa3a085b7afc86c8e58885d9b3918c6fec6aee68cf1b2"},
    {"two_streams",664,"604c75b2bb5d691562fd189acf3f4566e04b6d6f56eeb9cfdc89f9dda98a5a4c"},
    {"q8_sparse",528,"0cb3598ee34704f8487fb5bd1ee9719299f7a8eef20431c08cc10d3f68aab73a"},
};
static void golden_export(const char *name,llama_kv_cache &cache,llama_seq_id seq_id) {
    writer output;cache.state_write(output,seq_id);
    const auto digest=hash_sha256_hex(output.bytes.data(),output.bytes.size());
    const golden_wire *expected=nullptr;
    for(const auto &entry:golden_wires)if(std::strcmp(name,entry.name)==0){expected=&entry;break;}
    check(expected!=nullptr);check(output.bytes.size()==expected->bytes);check(digest==expected->sha256);
    std::printf("EXPORT_WIRE_GOLDEN_PASS name=%s bytes=%zu sha256=%s\n",name,output.bytes.size(),digest.c_str());
}
static void golden_export_cases(llama_model &model) {
    auto make=[&](uint32_t window=0,llama_swa_type swa=LLAMA_SWA_TYPE_NONE,bool unified=true){
        auto cache=std::make_unique<llama_kv_cache>(model,false,model.hparams,GGML_TYPE_F32,GGML_TYPE_F32,false,false,unified,32,2,window,swa,nullptr,nullptr,nullptr,nullptr);
        cache->clear(true);return cache;
    };
    {auto cache=make();golden_export("empty",*cache,-1);}
    {auto cache=make();add(*cache,0,8);initialize_golden_k(*cache);golden_export("contiguous_below_capacity",*cache,0);golden_export("missing_sequence",*cache,1);}
    {auto cache=make();add(*cache,0,32);initialize_golden_k(*cache);golden_export("full_capacity",*cache,0);}
    {auto cache=make();add(*cache,0,12);check(cache->seq_rm(0,0,2));check(cache->seq_rm(0,5,7));check(cache->seq_rm(0,10,12));
        check(cache->get_cells(uint32_t(0)).used_min()==2 && cache->get_cells(uint32_t(0)).used_max_p1()==10);
        initialize_golden_k(*cache);golden_export("leading_internal_and_trailing_gaps",*cache,0);}
    {auto cache=make();add(*cache,0,12);cache->seq_cp(0,1,3,9);check(cache->seq_rm(0,0,2));check(cache->seq_rm(0,6,12));initialize_golden_k(*cache);
        golden_export("shared_memberships_all",*cache,-1);golden_export("shared_memberships_seq0",*cache,0);golden_export("shared_memberships_seq1",*cache,1);}
    {auto cache=make(4,LLAMA_SWA_TYPE_STANDARD);add(*cache,0,12);initialize_golden_k(*cache);
        golden_export("standard_swa_selected",*cache,0);golden_export("standard_swa_all_unmasked",*cache,-1);}
    {auto cache=make(4,LLAMA_SWA_TYPE_CHUNKED);add(*cache,0,11);initialize_golden_k(*cache);golden_export("chunked_swa_selected",*cache,0);}
    {auto cache=make(0,LLAMA_SWA_TYPE_NONE,false);add(*cache,0,8);add(*cache,1,5);initialize_golden_k(*cache);golden_export("two_streams",*cache,-1);}
    {auto quantized=std::unique_ptr<llama_model>(llama_model_create(LLM_ARCH_LLAMA,llama_model_default_params()));init_model(*quantized);
        quantized->hparams.n_embd_head_k_full=32;quantized->hparams.n_embd_head_v_full=32;
        llama_kv_cache cache(*quantized,false,quantized->hparams,GGML_TYPE_Q8_0,GGML_TYPE_Q8_0,false,false,true,32,2,0,LLAMA_SWA_TYPE_NONE,nullptr,nullptr,nullptr,nullptr);
        cache.clear(true);add(cache,0,8);check(cache.seq_rm(0,2,4));initialize_golden_k(cache);golden_export("q8_sparse",cache,0);}
}

struct reader : llama_io_read_i {
    const std::vector<uint8_t> & bytes;
    size_t cursor = 0, reservations = 0, reserved = 0, fail_at = 0;
    bool fail_registration = false;
    std::vector<size_t> requested;
    std::vector<std::function<void()>> writes, callbacks;
    explicit reader(const std::vector<uint8_t> & bytes) : bytes(bytes) {}
    void read(void * dst, size_t size) override {
        if (cursor > bytes.size() || size > bytes.size() - cursor) { throw std::runtime_error("truncated test input"); }
        if (size) { std::memcpy(dst, bytes.data() + cursor, size); }
        cursor += size;
    }
    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        auto payload = read_payload(size); stage_tensor_payload(tensor, payload, 0, offset, size);
    }
    void stage_tensor_set(ggml_tensor * tensor, const void * src, size_t offset, size_t size) override {
        if (offset > ggml_nbytes(tensor) || size > ggml_nbytes(tensor) - offset) { throw std::runtime_error("bad test tensor range"); }
        std::vector<uint8_t> value(size);
        if (size) { std::memcpy(value.data(), src, size); }
        writes.emplace_back([tensor, offset, value = std::move(value)] {
            ggml_backend_tensor_set(tensor, value.data(), offset, value.size());
        });
    }
    void stage_tensor_clear(ggml_tensor * tensor, size_t offset, size_t size) override {
        std::vector<uint8_t> zeros(size); stage_tensor_set(tensor, zeros.data(), offset, size);
    }
    void on_commit(std::function<void()> callback) override {
        if (fail_registration) { throw std::bad_alloc(); }
        callbacks.push_back(std::move(callback));
    }
    void commit() override { for (auto & f : writes) { f(); } for (auto & f : callbacks) { f(); } cancel(); }
    void cancel() override { writes.clear(); callbacks.clear(); }
    size_t n_bytes() override { return cursor; }
    void reserve_metadata(size_t size) override {
        requested.push_back(size);
        ++reservations;
        if (fail_at == reservations) { throw std::bad_alloc(); }
        if (size > 192ull*1024*1024 - reserved) { throw std::bad_alloc(); }
        reserved += size;
    }
};

static void unordered_restore_case() {
    auto model=std::unique_ptr<llama_model>(llama_model_create(LLM_ARCH_LLAMA,llama_model_default_params()));init_model(*model);
    auto make=[&]{auto cache=std::make_unique<llama_kv_cache>(*model,false,model->hparams,GGML_TYPE_F32,GGML_TYPE_F32,false,false,true,32,2,0,LLAMA_SWA_TYPE_NONE,nullptr,nullptr,nullptr,nullptr);cache->clear(true);return cache;};
    auto source=make();
    llama_seq_id sequence=0;
    std::vector<llama_token> tokens(4,1);
    std::vector<llama_pos> positions{9,2,9,1};
    std::vector<int32_t> counts(4,1);
    std::vector<llama_seq_id*> ids(4,&sequence);
    llama_ubatch batch={};batch.n_tokens=batch.n_seq_tokens=4;batch.n_seqs=batch.n_seqs_unq=batch.n_pos=1;
    batch.token=tokens.data();batch.pos=positions.data();batch.n_seq_id=counts.data();batch.seq_id=ids.data();batch.seq_id_unq=&sequence;
    auto slots=source->find_slot(batch,false);check(!slots.empty());source->apply_ubatch(slots,batch);initialize_golden_k(*source);
    writer saved;source->state_write(saved,0);
    auto target=make();reader input(saved.bytes);
    llama_kv_cache::slot_info_vec_t mirrored(1);mirrored[0].resize(1);mirrored[0].strm[0]=0;mirrored[0].idxs[0]={7,3,10,2};
    target->state_read_sinfo(input,0,0,nullptr,&mirrored);
    check(target->seq_pos_max(0)<0);input.commit();
    const std::set<std::pair<llama_pos,uint32_t>> expected{{1,2},{2,3},{9,7},{9,10}};
    check(target->get_cells(uint32_t(0)).seq_pos_get(0)==expected);
    check(target->seq_pos_min(0)==1 && target->seq_pos_max(0)==9);
    for(size_t i=0;i<positions.size();++i){
        const auto row=mirrored[0].idxs[0][i];
        check(target->get_cells(uint32_t(0)).pos_get(row)==positions[i]);
        check(target->get_cells(uint32_t(0)).seq_has(row,0));
        float before[4],after[4];ggml_backend_tensor_get(source->get_k_storage(0),before,i*sizeof(before),sizeof(before));
        ggml_backend_tensor_get(target->get_k_storage(0),after,row*sizeof(after),sizeof(after));check(std::memcmp(before,after,sizeof(before))==0);
    }
    check(target->get_cells(uint32_t(0)).get_used()==4);
}

static void ordinary_budget_cases() {
    for(bool ext:{false,true})for(bool out:{false,true}) {
        const auto positions=ext?GGML_MROPE_SECTIONS:1;
        const auto large=llama_ordinary_restore_budget_query(491520,500224,positions,ext,out);
        check(large.valid && large.persistent>=2ull*491520*64);
        check(large.fixed_parser>sizeof(llama_batch_allocr) && large.fixed_parser<1024*1024);
        check(large.runs_phase>=3ull*491520*2*sizeof(uint32_t));
        check(large.total==large.persistent+large.placement+large.outer_headers+
            std::max({large.parser_phase,large.runs_phase,large.output_phase}));
        const size_t preceding=491520ull*(256+positions*sizeof(llama_pos))+((500224+63)/64)*sizeof(uint64_t);
        check(preceding>large.total && preceding-large.total>36ull*1024*1024);
        const auto without_ext=llama_ordinary_restore_budget_query(491520,500224,positions,false,out);
        check(large.parser_phase-without_ext.parser_phase==(ext?491520ull*sizeof(llama_kv_cell_ext):0));
        const auto without_out=llama_ordinary_restore_budget_query(491520,500224,positions,ext,false);
        check(large.output_phase>=without_out.output_phase && (!out || large.output_phase>without_out.output_phase));

        auto model=std::unique_ptr<llama_model>(llama_model_create(LLM_ARCH_LLAMA,llama_model_default_params()));init_model(*model);
        if(ext)model->hparams.rope_type=LLAMA_ROPE_TYPE_MROPE;
        auto make=[&]{auto cache=std::make_unique<llama_kv_cache>(*model,false,model->hparams,GGML_TYPE_F32,GGML_TYPE_F32,false,false,true,32,2,0,LLAMA_SWA_TYPE_NONE,nullptr,nullptr,nullptr,nullptr);cache->clear(true);return cache;};
        auto source=make();add(*source,1,3);initialize_golden_k(*source);writer saved;source->state_write(saved,1);
        const auto bound=llama_ordinary_restore_budget_query(3,32,positions,ext,out);check(bound.valid);
        for(bool mirrored:{false,true}) {
            auto target=make();reader input(saved.bytes);llama_kv_cache::slot_info_vec_t mappings;
            llama_kv_cache::slot_info_vec_t prior(1);prior[0].resize(1);prior[0].strm[0]=0;prior[0].idxs[0]={4,6,8};
            check(llama_ordinary_restore_mapping(mirrored?&prior[0]:nullptr,3));
            target->state_read_sinfo(input,0,0,out?&mappings:nullptr,mirrored?&prior:nullptr);
            check(std::find(input.requested.begin(),input.requested.end(),bound.outer_headers)!=input.requested.end());
            check(std::find(input.requested.begin(),input.requested.end(),bound.total-bound.outer_headers)!=input.requested.end());
            check(target->seq_pos_max(0)<0 && input.n_bytes()==saved.bytes.size());
            input.commit();check(target->seq_pos_min(0)==0 && target->seq_pos_max(0)==2);
            if(out)check(mappings.size()==1 && mappings[0].idxs[0]==(mirrored?prior[0].idxs[0]:std::vector<uint32_t>{0,1,2}));
            for(size_t i=0;i<3;++i){float before[4],after[4];ggml_backend_tensor_get(source->get_k_storage(0),before,i*sizeof(before),sizeof(before));
                const size_t row=mirrored?prior[0].idxs[0][i]:i;ggml_backend_tensor_get(target->get_k_storage(0),after,row*sizeof(after),sizeof(after));
                check(std::memcmp(before,after,sizeof(before))==0);}
        }
        {auto target=make();reader refused(saved.bytes);refused.fail_at=3;bool failed=false;
            try{target->state_read_sinfo(refused,0,0,nullptr,nullptr);}catch(...){failed=true;}
            const auto no_out=llama_ordinary_restore_budget_query(3,32,positions,ext,false);
            check(failed && refused.requested.size()==3 && refused.requested.back()==no_out.total-no_out.outer_headers);
            check(target->state_restore_can_write_empty());}
        {auto target=make();add(*target,0,1);reader input(saved.bytes);target->state_read_sinfo(input,0,0,nullptr,nullptr);
            const size_t conservative=3*(256+positions*sizeof(llama_pos))+sizeof(uint64_t);
            check(input.requested.size()>=2 && input.requested[1]==conservative);
            check(target->seq_pos_max(0)==0);input.commit();check(target->seq_pos_max(0)==2);}
        {auto target=make();reader input(saved.bytes);llama_kv_cache::slot_info_vec_t prior(1);prior[0].resize(1);prior[0].strm[0]=0;prior[0].idxs[0]={0,1,2};
            prior[0].stage_slots={{0,0,0}};check(!llama_ordinary_restore_mapping(&prior[0],3));
            prior[0].stage_slots.clear();prior[0].group_stage_slots={0};check(!llama_ordinary_restore_mapping(&prior[0],3));
            target->state_read_sinfo(input,0,0,nullptr,&prior);
            const size_t conservative=3*(256+positions*sizeof(llama_pos))+sizeof(uint64_t);
            check(std::find(input.requested.begin(),input.requested.end(),conservative)!=input.requested.end());input.commit();check(target->seq_pos_max(0)==2);}
    }
    check(!llama_ordinary_restore_budget_query(33,32,1,false,false).valid);
    check(!llama_ordinary_restore_budget_query(3,32,0,false,false).valid);
    const auto huge=llama_ordinary_restore_budget_query(UINT32_MAX,UINT32_MAX,1,true,true);
    check(!huge.valid || huge.total>llama_storage::workspace_limit_bytes);
}

int main() {
    // Register only CPU: do not enumerate/load an installed HIP backend.
    ggml_backend_register(ggml_backend_cpu_reg());
    llama_backend_init();
    try {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model);
        auto make_kv = [&] {
            return std::make_unique<llama_kv_cache>(*model, false, model->hparams,
                GGML_TYPE_F32, GGML_TYPE_F32, false, false, true, 32, 2, 0,
                LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
        };
        auto source = make_kv();
        check(source->state_restore_can_write_empty());
        check(!source->llama_memory_i::state_restore_can_write_empty());
        add(*source, 1, 3);
        check(source->seq_pos_max(0) < 0);
        check(!source->state_restore_can_write_empty()); // another sequence owns destinations
        source->clear(false);
        check(source->state_restore_can_write_empty());
        {
            llama_kv_cache shared(*model, false, model->hparams, GGML_TYPE_F32, GGML_TYPE_F32,
                false, false, true, 32, 2, 0, LLAMA_SWA_TYPE_NONE,
                source.get(), nullptr, nullptr, nullptr);
            check(!shared.state_restore_can_write_empty());
            check(!source->state_restore_can_write_empty());
        }
        check(source->state_restore_can_write_empty());

        llama_kv_tail_store tail(2, 2, 4), other_tail(2, 2, 4);
        check(tail.state_restore_can_write_empty());
        tail.begin_batch(); check(!tail.state_restore_can_write_empty());
        tail.finish_batch(false, false); check(tail.state_restore_can_write_empty());
        tail.commit(1, {0, 0, 1}, 0, 1); check(!tail.state_restore_can_write_empty());
        static_assert(noexcept(tail.swap_logical_state_unchecked(other_tail)), "publication must not throw");
        check(tail.logical_state_swap_compatible(other_tail));
        tail.swap_logical_state_unchecked(other_tail);
        check(tail.state_restore_can_write_empty()); check(!other_tail.state_restore_can_write_empty());

        llama_memory_recurrent recurrent(*model, false, GGML_TYPE_F32, GGML_TYPE_F32,
            false, 4, 2, 0, false, [](uint32_t) { return false; });
        check(recurrent.state_restore_can_write_empty());
        recurrent.cells[0].seq_id.insert(1); recurrent.cells[0].pos = 0; recurrent.used = 1;
        check(!recurrent.state_restore_can_write_empty());
        recurrent.clear(false); check(recurrent.state_restore_can_write_empty());
        recurrent.cells[0].src0 = 2; recurrent.rs_z = 1; // stale graph inputs regenerated by find_slot
        check(recurrent.state_restore_can_write_empty());
        recurrent.cells[0].rs_pend = 1; check(!recurrent.state_restore_can_write_empty());
        recurrent.clear(false); check(recurrent.state_restore_can_write_empty());

        // The actual Qwen4 wrapper must include its independent indexer child.
        llama_memory_hybrid_idx hybrid(*model, false, GGML_TYPE_F32, GGML_TYPE_F32,
            false, 32, 0, LLAMA_SWA_TYPE_NONE, GGML_TYPE_F32, GGML_TYPE_F32,
            4, 2, 0, false, 8, false, true,
            [](uint32_t) { return true; }, [](uint32_t) { return false; }, [](uint32_t) { return true; });
        check(hybrid.state_restore_can_write_empty());
        add(*hybrid.get_mem_idx(), 1, 1); check(!hybrid.state_restore_can_write_empty());
        hybrid.clear(false); check(hybrid.state_restore_can_write_empty());
        add(*dynamic_cast<llama_kv_cache *>(hybrid.get_mem_attn()), 0, 1);
        check(!hybrid.state_restore_can_write_empty());
        hybrid.clear(false); check(hybrid.state_restore_can_write_empty());
        hybrid.get_mem_recr()->cells[0].seq_id.insert(0);
        check(!hybrid.state_restore_can_write_empty());
        hybrid.clear(false); check(hybrid.state_restore_can_write_empty());

        add(*source, 1, 3);
        // Both ordinary and framed metadata exports must respect the real
        // process-wide budget, including size-only callers of state_write.
        auto &pool=llama_storage::shared_workspace();
        for (llama_state_seq_flags flags : {llama_state_seq_flags(0), llama_state_seq_flags(LLAMA_STATE_SEQ_FLAGS_BODY_ONLY)}) {
            const auto baseline=pool.snapshot().reserved_bytes;
            auto occupied=pool.try_acquire(llama_storage::workspace_limit_bytes-baseline);
            check(bool(occupied));bool refused=false;
            try { writer blocked;source->state_write(blocked,-1,flags); } catch (...) { refused=true; }
            check(refused);occupied.reset();check(pool.snapshot().reserved_bytes==baseline);
            { writer accepted;source->state_write(accepted,-1,flags);check(!accepted.bytes.empty()); }
            check(pool.snapshot().reserved_bytes==baseline);
        }
        writer saved; source->state_write(saved);
        size_t reservation_count = 0;
        {
            auto target = make_kv(); reader input(saved.bytes);
            target->state_read(input);
            check(input.n_bytes() == saved.bytes.size());
            check(input.reserved > 0 && input.reserved < 192ull*1024*1024);
            check(target->state_restore_can_write_empty());
            reservation_count = input.reservations;
            input.commit(); check(!target->state_restore_can_write_empty());
            check(target->seq_pos_max(1) == source->seq_pos_max(1));
        }
        // Fail each budget acquisition; every failure preserves published maps.
        for (size_t failure = 1; failure <= reservation_count; ++failure) {
            auto target = make_kv(); reader input(saved.bytes); input.fail_at = failure;
            bool threw = false;
            try { target->state_read(input); } catch (...) { threw = true; }
            input.cancel(); check(threw); check(target->state_restore_can_write_empty());
        }
        // A failed replacement must also preserve a previously published
        // unrelated sequence, rather than merely leaving an empty destination.
        for (size_t failure = 1; failure <= reservation_count; ++failure) {
            auto target = make_kv(); add(*target, 0, 2);
            reader input(saved.bytes); input.fail_at = failure;
            bool threw = false;
            try { target->state_read(input); } catch (...) { threw = true; }
            input.cancel(); check(threw);
            check(target->seq_pos_max(0) == 1 && target->seq_pos_max(1) < 0);
        }
        for (bool registration : {false, true}) {
            auto target = make_kv();
            auto damaged = saved.bytes;
            if (!registration) { damaged.resize(damaged.size() - 1); }
            reader input(damaged); input.fail_registration = registration;
            bool threw = false;
            try { target->state_read(input); } catch (...) { threw = true; }
            input.cancel(); check(threw); check(target->state_restore_can_write_empty());
        }
        unordered_restore_case();
        ordinary_budget_cases();
        golden_export_cases(*model);
        std::printf("memory restore capability: %u checks, %zu budget failure points PASS\n", checks, reservation_count);
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what()); return 1;
    }
    llama_backend_free();
    return 0;
}
