// Actual archive scope/lookup fixture; no listener, model or generated output.
#include "server-output-origin-scope.h"
#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace fs = std::filesystem;
namespace scope = server_output_origin_scope;
namespace memory = server_memory_archive;
using request_json = nlohmann::json;
static size_t checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__)+": " #x+" : "+error); } while(false)
int main(int argc, char ** argv) {
    std::string error;
    try {
        if (argc != 2) throw std::runtime_error("provide private D: fixture base");
        const auto base=fs::absolute(fs::u8path(argv[1]));
#if defined(_WIN32)
        CHECK(base.root_name()==L"D:");
#endif
        const auto root=base/("rdna2-output-origin-scope-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(root);
        memory::archive archive(root/"archive",32*1024*1024,0);
        const memory::identity main{"scope-profile","scope-conversation","main"};
        const memory::identity child{main.profile_id,main.conversation_id,"a-child"};
        const auto append=[&](const memory::identity & id,const std::string & marker) {
            std::string output,sidecar;
            CHECK(archive.append_event(id,id.branch_id,"assistant","assistant_output","completed",
                {{"role","assistant"},{"content",marker}},output,error));
            CHECK(archive.append_auxiliary_event(id,id.branch_id,"runtime","output_origin_sidecar_v1","ready",marker,
                {{"output_source_id",output},{"marker",marker}},sidecar,error));
            return output;
        };
        const auto main_output=append(main,"main-receipt");
        const auto child_output=append(child,"child-receipt");
        CHECK(archive.active_branch(main,error)==child.branch_id && error.empty());
        const request_json body={{"action","list"},{"profile_id",main.profile_id},{"conversation_id",main.conversation_id}};
        memory::identity resolved;
        const auto resolve=[&](const request_json & request,const std::map<std::string,std::string> & headers={}) {
            CHECK(scope::resolve(archive,headers,request,resolved,error));
            CHECK(error.empty());
        };
        const auto has_output=[&](const std::string & output) {
            std::vector<memory::auxiliary_event_record> records;
            const bool ok=archive.get_recent_auxiliary_events_bounded(resolved,resolved.branch_id,"output_origin_sidecar_v1",
                32,1024*1024,4*1024*1024,records,error);
            if(!ok)return false;
            for(const auto & record:records)if(record.payload.value("output_source_id",std::string())==output)return true;
            return false;
        };
        resolve(body);
        CHECK(resolved.profile_id==main.profile_id && resolved.conversation_id==main.conversation_id && resolved.branch_id==child.branch_id);
        CHECK(has_output(child_output) && !has_output(main_output));
        auto request=body;request["branch_id"]="main";
        resolve(request);CHECK(resolved.branch_id=="main" && has_output(main_output) && !has_output(child_output));
        request["metadata"]={{"branch_id",child.branch_id}};
        resolve(request);CHECK(resolved.branch_id==child.branch_id);
        request["_llama_memory_archive"]={{"branch_id","main"}};
        resolve(request);CHECK(resolved.branch_id=="main");
        resolve(request,{{"x-LlAmA-BrAnCh-iD",child.branch_id}});CHECK(resolved.branch_id==child.branch_id);
        request=body;request["metadata"]={{"provider_profile_id","foreign-profile"}};
        resolve(request,{{"X-Llama-Profile-Id",main.profile_id}});CHECK(resolved.profile_id==main.profile_id);
        request={{"metadata",{{"provider_profile_id",main.profile_id},{"chat_id",main.conversation_id}}},
            {"conversation_id","lower-priority-conversation"}};
        resolve(request,{{"X-Conversation-Id","lower-priority-header"}});CHECK(resolved.conversation_id==main.conversation_id && resolved.branch_id==child.branch_id);
        request["metadata"].erase("chat_id");request["metadata"]["cache_chat_id"]=main.conversation_id;
        resolve(request);CHECK(resolved.conversation_id==main.conversation_id);
        resolve(body,{{"X-Llama-Conversation-Id","foreign-conversation"}});
        CHECK(resolved.conversation_id=="foreign-conversation" && !has_output(child_output));
        resolve(body,{{"X-Llama-Profile-Id","foreign-profile"}});
        CHECK(resolved.profile_id=="foreign-profile" && !has_output(child_output));
        resolve({{"profile_id",main.profile_id}},{{"X-Conversation-Id",main.conversation_id}});
        CHECK(resolved.conversation_id==main.conversation_id && resolved.branch_id==child.branch_id);
        const auto reject=[&](const request_json & invalid,const std::map<std::string,std::string> & headers={}) {
            CHECK(!scope::resolve(archive,headers,invalid,resolved,error));CHECK(!resolved && !error.empty());
        };
        reject(request_json::array());reject(nullptr);reject({});
        for(const char * field:{"action","output_source_id","profile_id","conversation_id","branch_id"}) {
            auto bad=body;bad[field]=42;reject(bad);
        }
        for(const char * container:{"metadata","_llama_memory_archive"}) {
            auto bad=body;bad[container]="invalid";reject(bad);
            bad=body;bad[container]={{"branch_id",42}};reject(bad,{{"X-Llama-Branch-Id",child.branch_id}});
        }
        request=body;request["metadata"]={{"chat_id",false}};reject(request);
        request=body;request["_llama_memory_archive"]={{"transcript_scoped","true"}};reject(request);
        reject(body,{{"X-Llama-Branch-Id","main"},{"x-llama-branch-id",child.branch_id}});
        resolve(body,{{"X-Llama-Branch-Id","main"},{"x-llama-branch-id","main"}});CHECK(resolved.branch_id=="main");
        request=body;request["branch_id"]="bad branch";reject(request);
        request=body;request["conversation_id"]=std::string(1025,'c');reject(request);
        request_json anonymous={{"profile_id",main.profile_id},{"messages",request_json::array({{{"role","user"},{"content","fixture"}}})}};
        reject(anonymous);
        const memory::identity anonymous_id{main.profile_id,"anonymous-transcript-lineage-v1","anonymous-choice"};
        const auto anonymous_output=append(anonymous_id,"anonymous-receipt");
        anonymous["branch_id"]=anonymous_id.branch_id;
        resolve(anonymous);CHECK(resolved.conversation_id==anonymous_id.conversation_id && resolved.transcript_scoped && has_output(anonymous_output));
        request={{"profile_id",main.profile_id},{"conversation_id",anonymous_id.conversation_id}};
        reject(request); // naming the shared namespace does not authorize active selection
        request["branch_id"]=anonymous_id.branch_id;
        resolve(request);CHECK(has_output(anonymous_output));
        request["branch_id"]="nonexistent-anonymous-branch";reject(request);
        request["branch_id"]=child.branch_id;reject(request); // exists in a different conversation only
        anonymous["profile_id"]="foreign-profile";reject(anonymous);
        CHECK(scope::validate_request({{"action","status"}},error));
        CHECK(!scope::validate_request({{"action",42}},error));
        // Metadata inspection never changes the active branch or merges data.
        CHECK(archive.active_branch(main,error)==child.branch_id);
        std::cout<<"output-origin-scope checks="<<checks<<" PASS; fixture="<<root.u8string()<<"\n";
        return 0;
    } catch(const std::exception & ex) {
        std::cerr<<"output-origin-scope FAIL: "<<ex.what()<<"\n";return 1;
    }
}
