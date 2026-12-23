#include "server-idle-ssd-edit-check.h"
#include <cstdio>
#include <numeric>
#include <stdexcept>

namespace check = server_idle_ssd_edit_check;
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr,"line %d: %s\n",__LINE__,#expr); return 1; } } while (0)

int main() {
    llama_tokens ids(1024);
    std::iota(ids.begin(),ids.end(),1);
    server_tokens saved(ids,false);
    const auto dense=check::check(saved,ids.size(),nullptr,8,0,1267);
    CHECK(dense.outcome==check::status::checked && dense.count==3);
    for (const auto &p:dense.probes) {
        CHECK(p.lexical==p.edit && p.planned==p.edit-p.edit%8);
    }
    CHECK(saved.get_tokens_with_media()==ids);
    server_checkpoint_storage::manifest state;
    state.prompt_tokens=ids.size();
    for (int n:{32,64,128,256,512,768,960}) {
        server_checkpoint_storage::descriptor d;
        d.n_tokens=n;d.pos_min=0;d.pos_max=n-1;
        state.entries.push_back(d);
    }
    const std::vector<size_t> pinned{32};
    const auto hybrid=check::check(saved,ids.size(),&state,1,3,1267,pinned);
    CHECK(hybrid.outcome==check::status::checked && hybrid.count==3);
    for (const auto &p:hybrid.probes) {
        CHECK(p.planned==p.expected && p.planned<=p.edit);
        CHECK(p.planned==32 || p.planned==768 || p.planned==960);
    }
    const auto missing=check::check(saved,ids.size(),&state,1,3,1267,{31});
    CHECK(missing.outcome==check::status::unavailable);
    // A saved descriptor's native extent can differ from its token count.
    // The planner must reject a checkpoint whose positions cross the edit.
    server_checkpoint_storage::manifest positioned;
    positioned.prompt_tokens=ids.size();
    server_checkpoint_storage::descriptor shifted;
    shifted.n_tokens=32;shifted.pos_min=800;shifted.pos_max=900;
    positioned.entries.push_back(shifted);
    const auto extent=check::check(saved,ids.size(),&positioned,1,1,1267,{32});
    CHECK(extent.outcome==check::status::checked && extent.count==3);
    for (const auto &p:extent.probes) CHECK(p.planned==(p.edit>=900 ? 32u : 0u));
    const auto cancelled=check::check(saved,ids.size(),nullptr,1,0,1267,{},[] {return true;});
    CHECK(cancelled.outcome==check::status::cancelled && cancelled.count==0);
    size_t yield_checks=0;
    const auto interrupted=check::check(saved,ids.size(),nullptr,1,0,1267,{},
            [&] {return ++yield_checks>2;});
    CHECK(interrupted.outcome==check::status::cancelled && interrupted.count==1);
    const auto invalid=check::check(saved,ids.size()+1,nullptr,1,0,1267);
    CHECK(invalid.outcome==check::status::unavailable);
    llama_tokens large(check::max_tokens+100,1);
    server_tokens large_saved(large,false);
    const auto bounded=check::check(large_saved,large.size(),nullptr,1,0,1267);
    CHECK(bounded.outcome==check::status::checked && bounded.examined_tokens==check::max_tokens);
    // Keep the full saved descriptor/pin domain while sampling a bounded token
    // prefix: a retained checkpoint beyond that prefix must not be invented as
    // a valid rollback point, or removed before retention is calculated.
    server_checkpoint_storage::manifest full;
    full.prompt_tokens=large.size();
    for (const size_t n : {size_t(32),size_t(4096),check::max_tokens+64}) {
        server_checkpoint_storage::descriptor d;
        d.n_tokens=int64_t(n);d.pos_min=0;d.pos_max=llama_pos(n-1);
        full.entries.push_back(d);
    }
    const auto bounded_recurrent=check::check(large_saved,large.size(),&full,1,2,1267,{32});
    CHECK(bounded_recurrent.outcome==check::status::checked && bounded_recurrent.count==3);
    CHECK(bounded_recurrent.examined_tokens==check::max_tokens);
    for (const auto &p:bounded_recurrent.probes) CHECK(p.planned==(p.edit>=32 ? 32u : 0u));
    std::puts("idle SSD edit checker PASS");
    return 0;
}
