#include "server-output-origin-tags.h"
#include "hash/hash.h"
#include "nlohmann/json.hpp"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>

namespace fs=std::filesystem;
namespace tags=server_output_origin_tags;
using json=server_memory_archive::json;
static size_t checks=0;
#define CHECK(x) do{++checks;if(!(x))throw std::runtime_error(std::string("line ")+std::to_string(__LINE__)+": "+#x+" : "+error);}while(0)
static std::string sha(const std::string & text){return hash_sha256_hex(text.data(),text.size());}

int main(int argc,char ** argv) {
    std::string error;
    try {
        if(argc!=2)throw std::runtime_error("provide owned D: fixture base");
        const auto base=fs::absolute(argv[1]);
        if(base.root_name()!=L"D:")throw std::runtime_error("fixture must stay on D:");
        const auto root=base/("output-origin-worker-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(root);
        constexpr uint64_t quota=32*1024*1024;
        server_memory_archive::archive archive(root/"archive",quota,0);
        const server_memory_archive::identity id{"origin-worker-profile","origin-worker-conversation","origin-worker-branch"};
        auto add=[&](const std::string & role,const std::string & kind,const std::string & status,const json & payload) {
            std::string source;
            CHECK(archive.append_event(id,id.branch_id,role,kind,status,payload,source,error));return source;
        };
        const auto source=add("user","user","complete",{{"content","VERIFIED SOURCE TEXT"}});
        const std::string decoded=u8"decoded\nresult café";
        const json wrapper={{"_llama_tool_result_v1",{{"result_bytes",decoded},{"receipt_source_id","aux-"+std::string(64,'a')},
            {"receipt_sha256",std::string(64,'b')}}}};
        const auto reserved=add("tool","tool","complete",{{"content",wrapper.dump()}});
        const auto parts=add("tool","tool","complete",{{"content",json::array({
            json({{"type","text"},{"text","PART-ONE"}}),json({{"type","text"},{"text","PART-TWO"}})})}});
        const std::string output="prefix VERIFIED SOURCE TEXT / "+decoded+" / PART-ONE suffix";
        const json message={{"role","assistant"},{"content",output},{"reasoning_content","hidden reasoning"}};
        const auto output_source=add("assistant","assistant_output","completed",message);
        tags::output_job job;job.archive_root=root/"archive";job.quota_bytes=quota;job.id=id;job.branch=id.branch_id;
        job.output_source_id=output_source;job.output_json_pointer="/content";job.exact_visible_utf8=output;
        job.operation_id="operation-completed";job.status="completed";job.visible_source_ids={source,output_source};
        job.retrieved_source_ids={reserved,parts};job.tag_limits.min_match_bytes=4;
        const auto original_job=job;
        tags::worker worker;
        CHECK(worker.enqueue_output_tags(job,&error));
        job.exact_visible_utf8="mutated caller buffer after enqueue";job.visible_source_ids.clear();
        CHECK(worker.wait_idle_for_tests(std::chrono::seconds(30)));
        auto stats=worker.snapshot();CHECK(stats.completed==1 && stats.failed==0 && stats.pending_bytes==0);
        auto fetch=[&](const tags::output_job & actual,json & receipt,std::string & receipt_source) {
            CHECK(archive.get_auxiliary_event(id,id.branch_id,"output_origin_sidecar_v1",tags::sidecar_key(actual),receipt,receipt_source,error));
        };
        json sidecar;std::string sidecar_source;fetch(original_job,sidecar,sidecar_source);
        CHECK(sidecar.at("output_source_id")==output_source && sidecar.at("output_sha256")==sha(output));
        CHECK(sidecar.at("output_status")=="completed" && sidecar.at("output_complete")==true);
        CHECK(sidecar.at("operation_id")==original_job.operation_id && sidecar.at("choice_index")==0);
        CHECK(sidecar.at("tags").at("scope").at("profile_id")==id.profile_id);
        CHECK(sidecar.at("tags").at("scope").at("conversation_id")==id.conversation_id);
        CHECK(sidecar.at("tags").at("scope").at("branch_id")==id.branch_id);
        CHECK(sidecar.at("output_source_sha256")==sha(message.dump()));
        CHECK(sidecar.at("selection_policy").at("self_source_was_supplied")==true);
        for(const auto & prior:sidecar.at("selection_policy").at("admitted_prior_source_ids"))CHECK(prior!=output_source);
        bool saw_reserved=false,saw_parts=false;
        for(const auto & span:sidecar.at("tags").at("spans")) {
            if(!span.contains("source"))continue;
            const auto & origin=span.at("source");CHECK(origin.at("source_id")!=output_source);
            if(origin.at("source_id")==reserved) {
                saw_reserved=true;CHECK(origin.at("offset_domain")=="decoded_tool_result_utf8");
                CHECK(origin.at("source_byte_offset")==0 && origin.at("byte_length")==decoded.size());
            }
            if(origin.at("source_id")==parts)saw_parts=true;
        }
        CHECK(saw_reserved && saw_parts && sidecar.at("tags").at("causal_copy_claim")==false);
        {std::ofstream file(root/"completed-sidecar.json",std::ios::binary);file<<sidecar.dump(2);CHECK(bool(file));}
        json unchanged;
        CHECK(archive.get_json(id,id.branch_id,output_source,unchanged,error) && unchanged==message);
        CHECK(worker.enqueue_output_tags(original_job,&error));CHECK(worker.wait_idle_for_tests(std::chrono::seconds(30)));
        json duplicate;std::string duplicate_source;fetch(original_job,duplicate,duplicate_source);
        CHECK(duplicate==sidecar && duplicate_source==sidecar_source); // immutable retry

        const std::string partial="partial output retained unchanged";
        const json stopped={{"role","assistant"},{"content",partial}};
        const auto partial_source=add("assistant","assistant_output","stopped",stopped);
        auto partial_job=original_job;partial_job.output_source_id=partial_source;partial_job.exact_visible_utf8=partial;
        partial_job.status="stopped";partial_job.choice_index=1;partial_job.operation_id="operation-stopped";
        partial_job.visible_source_ids={partial_source};partial_job.retrieved_source_ids.clear();
        CHECK(worker.enqueue_output_tags(partial_job,&error));CHECK(worker.wait_idle_for_tests(std::chrono::seconds(30)));
        json partial_sidecar;std::string partial_receipt;fetch(partial_job,partial_sidecar,partial_receipt);
        CHECK(partial_sidecar.at("output_status")=="stopped" && partial_sidecar.at("output_complete")==false);
        CHECK(partial_sidecar.at("completion_basis")=="archived_status_not_completed");
        CHECK(partial_sidecar.at("selection_policy").at("admitted_prior_source_ids").empty());
        CHECK(partial_sidecar.at("tags").at("spans").size()==1);
        CHECK(partial_sidecar.at("tags").at("spans").at(0).at("kind")=="generated_unmatched");
        CHECK(archive.get_json(id,id.branch_id,partial_source,unchanged,error) && unchanged==stopped);
        {std::ofstream file(root/"stopped-sidecar.json",std::ios::binary);file<<partial_sidecar.dump(2);CHECK(bool(file));}

        auto wrong=original_job;wrong.exact_visible_utf8="incorrect queued bytes";
        CHECK(worker.enqueue_output_tags(wrong,&error));CHECK(worker.wait_idle_for_tests(std::chrono::seconds(30)));
        CHECK(worker.snapshot().failed==1 && !worker.snapshot().last_error.empty());
        wrong=original_job;wrong.status="stopped";
        CHECK(worker.enqueue_output_tags(wrong,&error));CHECK(worker.wait_idle_for_tests(std::chrono::seconds(30)));
        CHECK(worker.snapshot().failed==2);
        wrong=original_job;wrong.output_json_pointer="/role";wrong.exact_visible_utf8="assistant";
        CHECK(worker.enqueue_output_tags(wrong,&error));CHECK(worker.wait_idle_for_tests(std::chrono::seconds(30)));
        CHECK(worker.snapshot().failed==3);
        wrong=original_job;wrong.visible_source_ids={"evt-"+std::string(64,'f')};wrong.retrieved_source_ids.clear();
        CHECK(worker.enqueue_output_tags(wrong,&error));CHECK(worker.wait_idle_for_tests(std::chrono::seconds(30)));
        CHECK(worker.snapshot().failed==4);
        auto legacy=original_job;
        legacy.output_source_id=add("assistant","assistant_output","unknown",message);
        legacy.status="unknown";legacy.visible_completed=true;
        CHECK(worker.enqueue_output_tags(legacy,&error));CHECK(worker.wait_idle_for_tests(std::chrono::seconds(30)));
        json legacy_receipt;std::string legacy_id;fetch(legacy,legacy_receipt,legacy_id);
        CHECK(legacy_receipt.at("output_status")=="unknown" && legacy_receipt.at("output_complete")==true);
        CHECK(legacy_receipt.at("host_visible_completed")==true && legacy_receipt.at("completion_basis")=="trusted_host_completed_final");
        const auto completed_legacy_key=tags::sidecar_key(legacy);
        legacy.visible_completed=false;
        CHECK(tags::sidecar_key(legacy)!=completed_legacy_key);
        CHECK(worker.enqueue_output_tags(legacy,&error));CHECK(worker.wait_idle_for_tests(std::chrono::seconds(30)));
        fetch(legacy,legacy_receipt,legacy_id);
        CHECK(legacy_receipt.at("output_complete")==false && legacy_receipt.at("completion_basis")=="archived_status_not_completed");
        auto contradictory=partial_job;contradictory.visible_completed=true;
        CHECK(!worker.enqueue_output_tags(contradictory,&error));
        contradictory.status="partial";CHECK(!worker.enqueue_output_tags(contradictory,&error));
        const auto optional_source=add("assistant","assistant_output","completed",{
            {"reasoning_content","explicitly visible reasoning"},
            {"tool_calls",json::array({json({{"function",{{"arguments","{\"value\":1}"}}}})})}});
        auto optional=original_job;optional.output_source_id=optional_source;optional.visible_source_ids.clear();optional.retrieved_source_ids.clear();
        optional.output_json_pointer="/reasoning_content";optional.exact_visible_utf8="explicitly visible reasoning";
        CHECK(worker.enqueue_output_tags(optional,&error));CHECK(worker.wait_idle_for_tests(std::chrono::seconds(30)));
        json optional_receipt;std::string optional_id;fetch(optional,optional_receipt,optional_id);
        CHECK(optional_receipt.at("output_json_pointer")=="/reasoning_content");
        optional.output_json_pointer="/tool_calls/0/function/arguments";optional.exact_visible_utf8="{\"value\":1}";
        CHECK(worker.enqueue_output_tags(optional,&error));CHECK(worker.wait_idle_for_tests(std::chrono::seconds(30)));
        fetch(optional,optional_receipt,optional_id);
        CHECK(optional_receipt.at("output_json_pointer")==optional.output_json_pointer);
        const std::string ignored="unadmitted-lowercase-metadata-only";
        const std::vector<std::pair<std::string,std::string>> expected_fields={
            {"/calls_and_results/0/result/result","SCALAR_RESULT_1270"},
            {"/calls_and_results/0/result/content","CONTENT_FIELD_1270"},
            {"/calls_and_results/0/result/text","TEXT_FIELD_1270"},
            {"/calls_and_results/0/result/plain_text_response","PLAIN_RESPONSE_1270"},
            {"/calls_and_results/0/result/instructions","INSTRUCTIONS_FIELD_1270"},
            {"/calls_and_results/0/result/result_bytes","BYTES_FIELD_1270"},
            {"/calls_and_results/0/result/results/0/excerpt","SEARCH_EXCERPT_1270"},
            {"/calls_and_results/1/result","DIRECT_RESULT_1270"},
            {"/calls_and_results/2/result/content/0/text","PART_A_1270"},
            {"/calls_and_results/2/result/content/1/text","PART_B_1270"},
            {"/calls_and_results/3/result/_llama_tool_result_v1/result_bytes",decoded},
            {"/calls_and_results/4/result/text",decoded}};
        const json dispatch={{"schema",1},{"assistant_message",{{"content",ignored}}},
            {"calls_and_results",json::array({
                json({{"call",{{"arguments",ignored}}},{"metadata",{{"text",ignored}}},
                    {"result",{{"result",expected_fields[0].second},{"content",expected_fields[1].second},
                        {"text",expected_fields[2].second},{"plain_text_response",expected_fields[3].second},
                        {"instructions",expected_fields[4].second},{"result_bytes",expected_fields[5].second},
                        {"results",json::array({json({{"excerpt",expected_fields[6].second},{"metadata",ignored}})})},
                        {"metadata",{{"text",ignored}}}}}}),
                json({{"result",expected_fields[7].second}}),
                json({{"result",{{"content",json::array({json({{"text",expected_fields[8].second}}),json({{"text",expected_fields[9].second}})})}}}}),
                json({{"result",wrapper}}),json({{"result",{{"text",wrapper.dump()}}}})})}};
        std::string dispatch_id;
        CHECK(archive.append_auxiliary_event(id,id.branch_id,"runtime","runtime_archive_tools_v1","completed",
            "exact-tool-dispatch",dispatch,dispatch_id,error));
        std::string dispatch_output;
        for(const auto & field:expected_fields)dispatch_output+=field.second+" | ";
        dispatch_output+=ignored;
        auto dispatch_job=original_job;dispatch_job.visible_source_ids={dispatch_id};dispatch_job.retrieved_source_ids.clear();
        dispatch_job.output_source_id=add("assistant","assistant_output","completed",{{"content",dispatch_output}});
        dispatch_job.exact_visible_utf8=dispatch_output;dispatch_job.operation_id="dispatch-enumeration-v2";
        // Preserve an already-issued v1 receipt rather than replacing it.
        const std::string old_key=sha(nlohmann::json{{"schema","output_origin_sidecar_key_v1"},
            {"operation_id",dispatch_job.operation_id},{"choice_index",dispatch_job.choice_index},
            {"output_source_id",dispatch_job.output_source_id},{"output_json_pointer",dispatch_job.output_json_pointer},
            {"visible_completed",dispatch_job.visible_completed},{"output_sha256",sha(dispatch_output)}}.dump());
        std::string old_id;
        CHECK(archive.append_auxiliary_event(id,id.branch_id,"runtime","output_origin_sidecar_v1","ready",old_key,
            {{"schema","old-immutable-test-receipt"}},old_id,error));
        CHECK(tags::sidecar_key(dispatch_job)!=old_key);
        CHECK(worker.enqueue_output_tags(dispatch_job,&error));CHECK(worker.wait_idle_for_tests(std::chrono::seconds(30)));
        json dispatch_receipt;std::string dispatch_receipt_id;fetch(dispatch_job,dispatch_receipt,dispatch_receipt_id);
        CHECK(dispatch_receipt.at("selection_policy").at("schema")=="prior_visible_and_retrieved_scalar_fields_v2");
        std::set<std::string> pointers;
        for(const auto & field:dispatch_receipt.at("selection_policy").at("fields"))pointers.insert(field.at("json_pointer").get<std::string>());
        CHECK(pointers.size()==expected_fields.size());
        for(const auto & field:expected_fields)CHECK(pointers.count(field.first)==1);
        std::set<std::string> witnessed;
        for(const auto & span:dispatch_receipt.at("tags").at("spans"))if(span.contains("source")) {
            const auto offset=span.at("output_byte_offset").get<size_t>(),length=span.at("byte_length").get<size_t>();
            CHECK(offset+length<=dispatch_output.size()-ignored.size());
            CHECK(span.at("source").at("source_id")==dispatch_id);
            CHECK(pointers.count(span.at("source").at("json_pointer").get<std::string>())==1);
            for(const auto & field:expected_fields)
                if(dispatch_output.substr(offset,length)==field.second && span.at("source").at("json_pointer")==field.first)
                    witnessed.insert(field.first);
        }
        for(size_t i=0;i+1<expected_fields.size();++i)CHECK(witnessed.count(expected_fields[i].first)==1);
        json old_receipt;std::string old_after;
        CHECK(archive.get_auxiliary_event(id,id.branch_id,"output_origin_sidecar_v1",old_key,old_receipt,old_after,error));
        CHECK(old_after==old_id && old_receipt.at("schema")=="old-immutable-test-receipt");
        {std::ofstream file(root/"dispatch-sidecar-v2.json",std::ios::binary);file<<dispatch_receipt.dump(2);CHECK(bool(file));}
        // Shape alone does not grant the dispatch policy to another event kind.
        dispatch_job.visible_source_ids={add("user","message","completed",dispatch)};
        dispatch_job.operation_id="wrong-kind-no-dispatch-enumeration";
        CHECK(worker.enqueue_output_tags(dispatch_job,&error));CHECK(worker.wait_idle_for_tests(std::chrono::seconds(30)));
        fetch(dispatch_job,dispatch_receipt,dispatch_receipt_id);
        CHECK(dispatch_receipt.at("selection_policy").at("fields").empty());
        CHECK(dispatch_receipt.at("tags").at("spans").size()==1 &&
            dispatch_receipt.at("tags").at("spans").at(0).at("kind")=="generated_unmatched");
        const auto prior_refused=worker.snapshot().refused;
        worker.record_refusal("host field exceeds bounded copy policy");
        CHECK(worker.snapshot().refused==prior_refused+1 && worker.snapshot().last_error=="host field exceeds bounded copy policy");
        CHECK(&tags::runtime_worker()==&tags::runtime_worker());
        CHECK(archive.get_json(id,id.branch_id,output_source,unchanged,error) && unchanged==message);

        // Zero archive quota means unlimited under the default policy and must be accepted.
        auto unlimited_job = original_job;
        unlimited_job.quota_bytes = 0;
        unlimited_job.operation_id = "operation-unlimited-quota";
        CHECK(worker.enqueue_output_tags(unlimited_job, &error));
        CHECK(worker.wait_idle_for_tests(std::chrono::seconds(30)));
        json unlimited_sidecar;
        std::string unlimited_source;
        fetch(unlimited_job, unlimited_sidecar, unlimited_source);
        CHECK(unlimited_sidecar.at("operation_id") == unlimited_job.operation_id);

        tags::queue_limits tiny;tiny.max_pending_bytes=1;
        tags::worker bounded(tiny);CHECK(!bounded.enqueue_output_tags(original_job,&error));CHECK(bounded.snapshot().refused==1);
        auto over_limits=original_job;over_limits.tag_limits.max_source_json_bytes=4*1024*1024+1;
        CHECK(!worker.enqueue_output_tags(over_limits,&error));
        CHECK(worker.snapshot().refused==prior_refused+2);
        tags::queue_limits invalid;invalid.max_jobs=0;
        tags::worker unavailable(invalid);CHECK(!unavailable.enqueue_output_tags(original_job,&error));CHECK(unavailable.snapshot().refused==1);
        tags::queue_limits small_sidecar;small_sidecar.max_sidecar_bytes=16;
        tags::worker too_large(small_sidecar);CHECK(too_large.enqueue_output_tags(original_job,&error));
        CHECK(too_large.wait_idle_for_tests(std::chrono::seconds(30)) && too_large.snapshot().failed==1);
        {
            tags::queue_limits short_queue;short_queue.max_jobs=2;
            tags::worker shutdown(short_queue);
            for(size_t i=0;i<20;++i) {
                auto queued=original_job;queued.operation_id="shutdown-operation-"+std::to_string(i);
                shutdown.enqueue_output_tags(queued);
                const auto current=shutdown.snapshot();
                CHECK(current.queued+current.in_flight<=2 && current.pending_bytes<=short_queue.max_pending_bytes);
            }
        } // queued copies are dropped/cancelled; no request references survive
        std::cout<<"async output origin checks="<<checks<<" PASS; raw output unchanged, stopped partial and no self match\nretained_fixture="<<root.u8string()<<"\n";
        return 0;
    }catch(const std::exception & ex){std::cerr<<ex.what()<<"\n";return 1;}
}
