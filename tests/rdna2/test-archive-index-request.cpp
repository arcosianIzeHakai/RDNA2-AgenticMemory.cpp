#include "../../tools/server/server-archive-index-request.h"
#include "hash/hash.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using namespace server_memory_archive;
using namespace server_archive_corpus_index;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) { std::fprintf(stderr,"line %d: %s\n",__LINE__,#x); throw std::runtime_error(#x); } } while (0)

static fs::path new_root(const char * label) {
    return fs::path("D:/Codex/work/RDNA2-16GB-Runtime/.archive-index-request") /
            (std::string(label) + "-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
}

static draft_scope scope() {
    return {std::string(64,'1'),std::string(64,'2'),std::string(64,'3')};
}

static limits test_limits() {
    limits out;
    out.page_entries=8;
    out.max_text_chunk_bytes=4096;
    out.max_tokens_per_chunk=4096;
    out.resident_budget_bytes=4*1024*1024;
    out.disk_budget_bytes=128*1024*1024;
    return out;
}

static bounded_tokenizer byte_tokenizer() {
    return [](std::string_view text,size_t maximum,llama_tokens & tokens,std::string & error) {
        tokens.clear();
        error.clear();
        if (text.size()>maximum) { error="fixture tokenizer limit";return false; }
        tokens.reserve(text.size());
        for (unsigned char c : text) tokens.push_back(llama_token(c)+1);
        return true;
    };
}

static llama_tokens encode(std::string_view text) {
    llama_tokens out;
    for (unsigned char c : text) out.push_back(llama_token(c)+1);
    return out;
}

static void append(archive & db,const identity & id,const std::string & key,const std::string & text) {
    std::string source,error;
    CHECK(db.append_auxiliary_event(id,id.branch_id,"user","message","success",key,
            json{{"role","user"},{"content",text}},source,error));
    CHECK(error.empty() && !source.empty());
}

template<class Predicate> static void until(Predicate predicate) {
    const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(15);
    while(!predicate()) {
        if(std::chrono::steady_clock::now()>=deadline) throw std::runtime_error("archive request test deadline");
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
}

static void test_build_ready_provider_restart_and_binding() {
    const fs::path root=new_root("ready");
    fs::create_directories(root);
    archive db(root/"archive",256*1024*1024,0);
    const identity id{"request-profile","request-chat","main",false};
    append(db,id,"first","archived answer COMMON-ANCHOR-17 next-step completed.");
    const auto cfg=scope();
    auto bounds=test_limits();
    server_archive_index_request manager;

    std::string error;
    CHECK(!manager.acquire_provider(db,id,cfg,256,bounds.resident_budget_bytes,1,{},error));
    CHECK(error.empty()); // no active generation is the normal opt-in miss path
    CHECK(manager.enqueue_build(db,id,cfg,256,byte_tokenizer(),bounds)==
            server_archive_index_worker::admission::queued);
    until([&] { return manager.snapshot().status==server_archive_index_request::state::ready; });
    const auto first_receipt=manager.snapshot();
    CHECK(first_receipt.error.empty() && first_receipt.generation_id.size()==64 && !first_receipt.reused_generation);

    auto provider=manager.acquire_provider(db,id,cfg,256,bounds.resident_budget_bytes,4,{},error);
    CHECK(provider && error.empty());
    llama_tokens proposal;
    size_t matched=0;
    CHECK(provider->draft(encode("COMMON-ANCHOR-17 "),4,proposal,matched,error));
    CHECK(error.empty() && matched==17 && proposal==encode("next"));

    // A high threshold naturally yields no proposal, without treating it as an error.
    auto high_threshold=manager.acquire_provider(db,id,cfg,256,bounds.resident_budget_bytes,4096,{},error);
    CHECK(high_threshold && error.empty());
    proposal={99}; matched=99;
    CHECK(!high_threshold->draft(encode("COMMON-ANCHOR-17 "),4,proposal,matched,error));
    CHECK(error.empty() && proposal.empty() && matched==0);

    identity wrong_branch=id; wrong_branch.branch_id="fork";
    CHECK(!manager.acquire_provider(db,wrong_branch,cfg,256,bounds.resident_budget_bytes,1,{},error));
    CHECK(error.empty());
    identity wrong_chat=id; wrong_chat.conversation_id="other-chat";
    CHECK(!manager.acquire_provider(db,wrong_chat,cfg,256,bounds.resident_budget_bytes,1,{},error));
    CHECK(error.empty());
    auto wrong_scope=cfg; wrong_scope.prefix_fingerprint=std::string(64,'4');
    CHECK(!manager.acquire_provider(db,id,wrong_scope,256,bounds.resident_budget_bytes,1,{},error));
    CHECK(error.empty());

    // A manager created after restart opens the published generation without
    // retaining the first manager's reader or worker.
    server_archive_index_request restarted;
    auto reopened=restarted.acquire_provider(db,id,cfg,256,bounds.resident_budget_bytes,1,{},error);
    CHECK(reopened && error.empty());
    proposal.clear(); matched=0;
    CHECK(reopened->draft(encode("COMMON-ANCHOR-17 "),4,proposal,matched,error));
    CHECK(proposal==encode("next") && matched==17 && error.empty());

    // Re-enqueueing the unchanged snapshot validates and reuses the same active generation.
    const auto completed_before=manager.worker_statistics().completed;
    CHECK(manager.enqueue_build(db,id,cfg,256,byte_tokenizer(),bounds)==
            server_archive_index_worker::admission::queued);
    until([&] { auto r=manager.snapshot(); return r.status==server_archive_index_request::state::ready && r.reused_generation; });
    CHECK(manager.snapshot().generation_id==first_receipt.generation_id);
    until([&] { return manager.worker_statistics().completed>completed_before; });
    manager.stop();
    restarted.stop();
}

static void test_duplicate_append_pending_cancel_and_borrowed_tokenizer_join() {
    const fs::path root=new_root("cancel");
    fs::create_directories(root);
    archive db(root/"archive",256*1024*1024,0);
    const identity id{"request-cancel-profile","request-cancel-chat","main",false};
    append(db,id,"before","first source that must be tokenized");
    auto bounds=test_limits();
    server_archive_index_request manager;
    std::mutex mutex;
    std::condition_variable changed;
    bool tokenizer_started=false,release_tokenizer=false,borrowed_alive=true,used_after_release=false;
    unsigned tokenizer_calls=0;
    bounded_tokenizer borrowed=[&](std::string_view text,size_t maximum,llama_tokens & tokens,std::string & error) {
        std::unique_lock<std::mutex> lock(mutex);
        ++tokenizer_calls;
        tokenizer_started=true;
        changed.notify_all();
        changed.wait(lock,[&]{return release_tokenizer;});
        if(!borrowed_alive) used_after_release=true;
        lock.unlock();
        return byte_tokenizer()(text,maximum,tokens,error);
    };
    const auto cfg=scope();
    CHECK(manager.enqueue_build(db,id,cfg,256,borrowed,bounds)==server_archive_index_worker::admission::queued);
    until([&] { std::lock_guard<std::mutex> lock(mutex);return tokenizer_started; });
    CHECK(manager.enqueue_build(db,id,cfg,256,borrowed,bounds)==server_archive_index_worker::admission::duplicate);
    const auto duplicate_receipt=manager.snapshot();
    CHECK(duplicate_receipt.status==server_archive_index_request::state::running);
    CHECK(duplicate_receipt.owner_key.size()==64 && duplicate_receipt.snapshot_key.size()==64);

    // Appending creates a newer pending key without cancelling the active job.
    append(db,id,"after","second source is outside the original snapshot");
    CHECK(manager.enqueue_build(db,id,cfg,256,borrowed,bounds)==server_archive_index_worker::admission::queued);
    auto queued=manager.worker_statistics();
    CHECK(queued.active && queued.pending);

    std::thread release([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
        { std::lock_guard<std::mutex> lock(mutex);release_tokenizer=true; }
        changed.notify_all();
    });
    manager.stop(); // joins before the borrowed tokenizer captures go out of scope
    release.join();
    unsigned calls_after_stop=0;
    {
        std::lock_guard<std::mutex> lock(mutex);
        borrowed_alive=false;
        calls_after_stop=tokenizer_calls;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    {
        std::lock_guard<std::mutex> lock(mutex);
        CHECK(tokenizer_calls==calls_after_stop && !used_after_release);
    }
    const auto stopped=manager.worker_statistics();
    CHECK(stopped.stopped && stopped.cancelled>=2 && !stopped.active && !stopped.pending);
    CHECK(manager.snapshot().stopped && manager.snapshot().status==server_archive_index_request::state::cancelled);
}

int main() {
    try {
        test_build_ready_provider_restart_and_binding();
        test_duplicate_append_pending_cancel_and_borrowed_tokenizer_join();
    } catch(const std::exception & e) {
        std::fprintf(stderr,"archive index request checks=%u error=%s\n",checks,e.what());
        return 1;
    }
    std::printf("archive index request checks=%u\n",checks);
}
