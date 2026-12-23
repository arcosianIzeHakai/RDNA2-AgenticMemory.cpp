#include "server-context.h"
#include "server-memory-archive.h"
#include "server-working-state-v2.h"
#include "common.h"
#include "hash/hash.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>

namespace fs=std::filesystem;
using json=server_memory_archive::json;
static unsigned checks=0;
#define CHECK(x) do {++checks;if(!(x)){std::fprintf(stderr,"line %d: %s\n",__LINE__,#x);throw std::runtime_error("working-state route assertion failed");}}while(0)
struct environment {
    std::string name,old;bool existed=false;
    explicit environment(std::string key):name(std::move(key)) {
        if(const auto * value=std::getenv(name.c_str())) {old=value;existed=true;}
    }
    void set(const std::string & value){
#if defined(_WIN32)
        _putenv_s(name.c_str(),value.c_str());
#else
        setenv(name.c_str(),value.c_str(),1);
#endif
    }
    ~environment(){
#if defined(_WIN32)
        _putenv_s(name.c_str(),existed?old.c_str():"");
#else
        if(existed)setenv(name.c_str(),old.c_str(),1);else unsetenv(name.c_str());
#endif
    }
};
struct owned_tree {fs::path path;~owned_tree(){std::error_code error;fs::remove_all(path,error);}};

int main() {
#if !defined(_WIN32)
    std::puts("Native archive route fixture is Windows-only");return 77;
#else
    try {
        const auto parent=fs::absolute(fs::current_path());CHECK(parent.root_name()==L"D:");
        const auto root=parent/("working-state-route-"+
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        CHECK(!fs::exists(root));CHECK(fs::create_directory(root));owned_tree cleanup{root};
        environment location("LLAMA_MEMORY_ARCHIVE_DIR"),quota("LLAMA_MEMORY_ARCHIVE_QUOTA_BYTES"),reserve("LLAMA_MEMORY_ARCHIVE_RESERVE_BYTES");
        location.set(root.u8string());quota.set("67108864");reserve.set("0");
        server_memory_archive::archive archive(root,67108864,0);
        const server_memory_archive::identity id{"route-profile","route-chat","main"};
        std::string original;
        for(unsigned i=0;i<300;++i)original+="  key="+std::to_string(i)+"; exact UTF-8: \xc3\xa9 \xf0\x9f\x8c\x99\r\n";
        const auto sources=archive.capture_messages(id,json::array({{{"role","user"},{"content",original}}}));
        CHECK(sources.error.empty() && sources.source_ids.size()==1);
        server_working_state_v2::exact_claim claim;
        claim.name=server_working_state_v2::field::goal;claim.value_utf8=original;
        claim.source_id=sources.source_ids[0];claim.has_source_slice=true;
        server_working_state_v2::head head;
        std::string error;
        const auto frontier=hash_sha256_hex(original.data(),original.size());
        CHECK(server_working_state_v2::publish_revision(archive,id,id.branch_id,"",{frontier,1},{claim},head,error));
        std::vector<server_working_state_v2::entry_ref> entries;
        CHECK(server_working_state_v2::read_revision_entries(archive,id,id.branch_id,head,0,entries,error));
        CHECK(entries.size()==1);

        // Construct routes only: no model, vocabulary, HTTP listener, queue
        // loop or inference is initialized by this fixture.
        common_params params;params.sleep_idle_seconds=-1;
        server_context context;server_routes routes(params,context);
        const std::function<bool()> stop=[]{return false;};
        auto get=[&](const std::string & source,uint64_t offset,size_t bytes,const std::string & profile="route-profile") {
            server_http_req request{{},{},"/v1/memory/get","","",{},stop};
            request.body=json({{"profile_id",profile},{"conversation_id",id.conversation_id},
                {"branch_id",id.branch_id},{"source_id",source},{"text_only",true},
                {"text_offset",offset},{"max_bytes",bytes}}).dump();
            return routes.post_memory_get(request);
        };
        std::string restored;uint64_t offset=0;
        for(unsigned pages=0;;++pages) {
            CHECK(pages<20);
            const auto response=get(entries[0].source_id,offset,3000);
            CHECK(response->status==200);
            const auto body=json::parse(response->data);
            CHECK(body.at("source_id")==entries[0].source_id);
            CHECK(body.at("text_offset").get<uint64_t>()==offset);
            restored+=body.at("text").get<std::string>();
            const auto next=body.at("next_offset").get<uint64_t>();
            CHECK(next>offset || !body.at("has_more").get<bool>());
            offset=next;
            if(!body.at("has_more").get<bool>())break;
        }
        CHECK(restored==original);
        const auto eof=get(entries[0].source_id,original.size()+100,100);CHECK(eof->status==200);
        const auto eof_body=json::parse(eof->data);
        CHECK(eof_body.at("text")=="");CHECK(!eof_body.at("has_more").get<bool>());
        CHECK(eof_body.at("text_offset").get<uint64_t>()==original.size());
        const auto response=get(head.source_id,0,16000);CHECK(response->status==200);
        const auto envelope=json::parse(response->data);
        const auto metadata=json::parse(envelope.at("text").get<std::string>());
        CHECK(metadata.at("schema")==2);
        CHECK(metadata.at("head").at("field_entry_counts")[0]==1);
        CHECK(metadata.at("head").at("frontier").at("count")==1);
        CHECK(get(entries[0].source_id,0,100,"foreign-profile")->status!=200);

        server_memory_archive::text_range expected;
        CHECK(archive.get_text_range(id,id.branch_id,sources.source_ids[0],0,16000,expected,error));
        const auto ordinary=get(sources.source_ids[0],0,16000);CHECK(ordinary->status==200);
        CHECK(json::parse(ordinary->data).at("text")==expected.text);

        std::string corrupt_source;
        CHECK(archive.append_auxiliary_event(id,id.branch_id,"memory","working_state_v2_head","derived",
            "malformed-head",{{"schema",2},{"invalid","must not flatten as normal text"}},corrupt_source,error));
        CHECK(get(corrupt_source,0,16000)->status!=200);
        std::printf("working-state route: %u model-free checks passed\n",checks);return 0;
    }catch(const std::exception & error){std::fprintf(stderr,"%s\n",error.what());return 1;}
#endif
}
