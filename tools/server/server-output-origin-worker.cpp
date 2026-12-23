#include "server-output-origin-tags.h"
#include "hash/hash.h"
#include "nlohmann/json.hpp"
#include <condition_variable>
#include <deque>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>

namespace server_output_origin_tags {
namespace {
using json=server_memory_archive::json;
std::string digest(const std::string & s){return hash_sha256_hex(s.data(),s.size());}
void error_to(std::string * out,const char * text) noexcept {if(out)try{*out=text;}catch(...){} }
size_t job_bytes(const output_job & job) {
    size_t bytes=sizeof(job)+job.archive_root.native().size()*sizeof(std::filesystem::path::value_type)+job.exact_visible_utf8.size();
    for(const auto * s:{&job.id.profile_id,&job.id.conversation_id,&job.id.branch_id,&job.branch,&job.output_source_id,
            &job.output_json_pointer,&job.operation_id,&job.status})bytes+=s->size();
    for(const auto * list:{&job.visible_source_ids,&job.retrieved_source_ids})
        for(const auto & source:*list)bytes+=sizeof(std::string)+source.size();
    return bytes;
}
bool output_pointer(const nlohmann::json & payload,const std::string & pointer) {
    if(pointer=="/content" || pointer=="/text" || pointer=="/reasoning_content")return true;
    if(payload.contains("content") && payload.at("content").is_array())
        for(size_t i=0;i<payload.at("content").size();++i)
            if(pointer=="/content/"+std::to_string(i)+"/text")return true;
    if(payload.contains("tool_calls") && payload.at("tool_calls").is_array())
        for(size_t i=0;i<payload.at("tool_calls").size();++i)
            if(pointer=="/tool_calls/"+std::to_string(i)+"/function/arguments")return true;
    return false;
}
std::vector<source_field> enumerate(const std::string & source,const std::string & kind,const nlohmann::json & payload,size_t remaining) {
    std::vector<source_field> fields;
    auto add=[&](source_field field) {
        if(fields.size()>=remaining)throw std::runtime_error("known scalar field count exceeds admission");
        fields.push_back(std::move(field));
    };
    auto scalar=[&](const std::string & pointer,const nlohmann::json & value) {
        if(!value.is_string())return;
        bool unwrap=false;
        const auto & text=value.get_ref<const std::string &>();
        const auto parsed=nlohmann::json::parse(text,nullptr,false);
        if(parsed.is_object() && parsed.size()==1 && parsed.contains("_llama_tool_result_v1"))unwrap=true;
        add({source,pointer,unwrap});
    };
    auto envelope=[&](const std::string & pointer,const nlohmann::json & value) {
        if(value.is_object() && value.size()==1 && value.contains("_llama_tool_result_v1")) {
            const auto & inner=value.at("_llama_tool_result_v1");
            if(!inner.is_object() || inner.size()!=3 || !inner.contains("result_bytes") || !inner.at("result_bytes").is_string() ||
                    !inner.contains("receipt_source_id") || !inner.at("receipt_source_id").is_string() ||
                    !inner.contains("receipt_sha256") || !inner.at("receipt_sha256").is_string())
                throw std::runtime_error("malformed archived reserved tool envelope");
            add({source,pointer+"/_llama_tool_result_v1/result_bytes",false});
        }
    };
    if(!payload.is_object())return fields;
    // The projected tool message refers to the durable dispatch event, not a
    // flattened JSON string. Only its actual result text fields are eligible;
    // call arguments, assistant prose and arbitrary metadata are not sources.
    if(kind=="runtime_archive_tools_v1") {
        if(!payload.contains("calls_and_results") || !payload.at("calls_and_results").is_array())return fields;
        const auto & calls=payload.at("calls_and_results");
        for(size_t i=0;i<calls.size();++i) {
            const auto & call=calls.at(i);
            if(!call.is_object() || !call.contains("result"))continue;
            const auto & result=call.at("result");const auto pointer="/calls_and_results/"+std::to_string(i)+"/result";
            scalar(pointer,result);envelope(pointer,result);
            if(!result.is_object())continue;
            for(const auto * name:{"result","content","text","plain_text_response","instructions","result_bytes"})
                if(result.contains(name)) {
                    const auto field=pointer+"/"+name;
                    scalar(field,result.at(name));envelope(field,result.at(name));
                }
            if(result.contains("content") && result.at("content").is_array()) {
                const auto & parts=result.at("content");
                for(size_t j=0;j<parts.size();++j)
                    if(parts.at(j).is_object() && parts.at(j).contains("text"))
                        scalar(pointer+"/content/"+std::to_string(j)+"/text",parts.at(j).at("text"));
            }
            if(result.contains("results") && result.at("results").is_array()) {
                const auto & results=result.at("results");
                for(size_t j=0;j<results.size();++j)
                    if(results.at(j).is_object() && results.at(j).contains("excerpt")) {
                        const auto field=pointer+"/results/"+std::to_string(j)+"/excerpt";
                        scalar(field,results.at(j).at("excerpt"));envelope(field,results.at(j).at("excerpt"));
                    }
            }
        }
        return fields;
    }
    if(payload.contains("content")) {
        const auto & content=payload.at("content");scalar("/content",content);envelope("/content",content);
        if(content.is_array())for(size_t i=0;i<content.size();++i) {
            const auto & part=content.at(i);
            if(part.is_object() && part.contains("text"))scalar("/content/"+std::to_string(i)+"/text",part.at("text"));
        }
    }
    for(const auto * name:{"text","result_bytes"})if(payload.contains(name))scalar(std::string("/")+name,payload.at(name));
    envelope("",payload);return fields;
}
}

std::string sidecar_key(const output_job & job) {
    return digest(nlohmann::json{{"schema","output_origin_sidecar_key_v2"},{"operation_id",job.operation_id},
        {"choice_index",job.choice_index},{"output_source_id",job.output_source_id},{"output_json_pointer",job.output_json_pointer},
        {"visible_completed",job.visible_completed},
        {"output_sha256",digest(job.exact_visible_utf8)}}.dump());
}

struct worker::impl {
    struct queued {output_job job;size_t bytes;};
    queue_limits limits;
    mutable std::mutex mutex;
    std::condition_variable changed;
    std::deque<queued> queue;
    std::atomic<bool> stopping{false};
    telemetry stats;
    std::thread thread;
    explicit impl(const queue_limits & l):limits(l){}
    std::string process(const output_job & job) {
        auto check_stop=[&] {if(stopping.load(std::memory_order_relaxed))throw std::runtime_error("derived tagging cancelled");};
        check_stop();server_memory_archive::archive archive(job.archive_root,job.quota_bytes,job.reserve_bytes);
        auto scan=archive.open_source_scan(job.id,job.branch,stats_error_scratch);
        if(!scan)throw std::runtime_error("output source snapshot unavailable");
        server_memory_archive::source_metadata output_metadata;bool found=false;std::string error;
        if(!scan->find(job.output_source_id,output_metadata,found,error) || !found ||
                output_metadata.role!="assistant" || output_metadata.kind!="assistant_output" || output_metadata.status!=job.status)
            throw std::runtime_error("output source/status is not the archived assistant output");
        json raw;
        if(!archive.get_json_bounded(job.id,job.branch,job.output_source_id,job.tag_limits.max_source_json_bytes,raw,error))
            throw std::runtime_error("output source integrity verification failed");
        const auto payload=nlohmann::json::parse(raw.dump());
        if(!output_pointer(payload,job.output_json_pointer))throw std::runtime_error("output pointer is not a visible text field");
        const auto & exact=payload.at(nlohmann::json::json_pointer(job.output_json_pointer));
        if(!exact.is_string() || exact.get<std::string>()!=job.exact_visible_utf8)
            throw std::runtime_error("archived output field differs from exact queued text");
        std::set<std::string> prior,visible(job.visible_source_ids.begin(),job.visible_source_ids.end()),
            retrieved(job.retrieved_source_ids.begin(),job.retrieved_source_ids.end());
        prior.insert(visible.begin(),visible.end());prior.insert(retrieved.begin(),retrieved.end());
        const bool excluded=prior.erase(job.output_source_id)!=0;
        std::vector<source_field> selected;json without_fields=json::array();
        for(const auto & source:prior) {
            check_stop();server_memory_archive::source_metadata metadata;
            if(!scan->find(source,metadata,found,error) || !found || metadata.raw_bytes>job.tag_limits.max_source_json_bytes)
                throw std::runtime_error("prior source is unavailable, foreign or over budget");
            if(!archive.get_json_bounded(job.id,job.branch,source,job.tag_limits.max_source_json_bytes,raw,error))
                throw std::runtime_error("prior source integrity verification failed");
            const auto fields=enumerate(source,metadata.kind,nlohmann::json::parse(raw.dump()),job.tag_limits.max_fields-selected.size());
            if(fields.empty())without_fields.push_back(source);
            selected.insert(selected.end(),fields.begin(),fields.end());
            if(selected.size()>job.tag_limits.max_fields)throw std::runtime_error("known scalar field count exceeds admission");
        }
        result tags;
        if(!tag(archive,job.id,job.branch,job.exact_visible_utf8,selected,tags,error,job.tag_limits,
                [&]{return stopping.load(std::memory_order_relaxed);}))throw std::runtime_error(error);
        check_stop();server_memory_archive::source_metadata checked;
        if(!scan->find(job.output_source_id,checked,found,error) || !found || checked.payload_sha256!=output_metadata.payload_sha256)
            throw std::runtime_error("output source snapshot changed before derived publication");
        json fields=json::array();
        for(const auto & field:selected)fields.push_back({{"source_id",field.source_id},{"json_pointer",field.json_pointer},
            {"view",field.tool_result_view?"decoded_tool_result_utf8":"decoded_scalar_utf8"}});
        json sidecar={{"schema","output_origin_sidecar_v1"},{"operation_id",job.operation_id},{"choice_index",job.choice_index},
            {"output_status",job.status},{"output_complete",job.status=="completed" || (job.status=="unknown" && job.visible_completed)},
            {"host_visible_completed",job.visible_completed},
            {"completion_basis",job.status=="completed"?"archived_status_completed":
                (job.status=="unknown" && job.visible_completed?"trusted_host_completed_final":"archived_status_not_completed")},
            {"output_source_id",job.output_source_id},{"output_source_sha256",output_metadata.payload_sha256},
            {"output_json_pointer",job.output_json_pointer},{"output_sha256",tags.output_sha256},{"output_bytes",tags.output_bytes},
            {"selection_policy",{{"schema","prior_visible_and_retrieved_scalar_fields_v2"},{"visible_source_ids",visible},
                {"retrieved_source_ids",retrieved},{"admitted_prior_source_ids",prior},{"excluded_output_source_id",job.output_source_id},
                {"self_source_was_supplied",excluded},{"fields",fields},{"sources_without_known_text_fields",without_fields},
                {"complete_for_declared_field_policy",true},{"min_match_bytes",job.tag_limits.min_match_bytes}}},
            {"tags",tags.to_json()}};
        if(sidecar.dump().size()>limits.max_sidecar_bytes)throw std::runtime_error("derived sidecar byte budget exceeded");
        std::string sidecar_source;
        if(!archive.append_auxiliary_event(job.id,job.branch,"runtime","output_origin_sidecar_v1","ready",
                sidecar_key(job),sidecar,sidecar_source,error))throw std::runtime_error("derived sidecar publication refused: "+error);
        return sidecar_source;
    }
    std::string stats_error_scratch; // background-thread-only archive diagnostic
    void run() noexcept {
        while(true) {
            queued current;
            {
                std::unique_lock<std::mutex> lock(mutex);
                changed.wait(lock,[&]{return stopping.load() || !queue.empty();});
                if(stopping.load() && queue.empty())break;
                current=std::move(queue.front());queue.pop_front();stats.queued=queue.size();stats.in_flight=1;
            }
            std::string source,error;
            try{source=process(current.job);}catch(const std::exception & ex){try{error=ex.what();}catch(...){}}
            catch(...){try{error="unknown derived tagging failure";}catch(...){}}
            {
                std::lock_guard<std::mutex> lock(mutex);
                if(!source.empty()){++stats.completed;stats.last_sidecar_source_id=std::move(source);stats.last_error.clear();}
                else if(stopping.load())++stats.cancelled;
                else {++stats.failed;try{stats.last_error=error.substr(0,256);}catch(...){}}
                stats.pending_bytes-=current.bytes;stats.in_flight=0;
            }
            changed.notify_all();
        }
    }
};

worker::worker(const queue_limits & l) noexcept {
    try {
        if(!l.max_jobs || l.max_jobs>16 || !l.max_pending_bytes || l.max_pending_bytes>8*1024*1024 ||
                !l.max_source_ids || l.max_source_ids>128 || !l.max_sidecar_bytes || l.max_sidecar_bytes>8*1024*1024)return;
        auto state=std::make_unique<impl>(l);
        state->thread=std::thread([ptr=state.get()]{ptr->run();});state_=std::move(state);
    }catch(...){}
}
worker::~worker() {
    if(!state_)return;
    {
        std::lock_guard<std::mutex> lock(state_->mutex);state_->stopping.store(true);
        for(const auto & queued:state_->queue)state_->stats.pending_bytes-=queued.bytes;
        state_->stats.cancelled+=state_->queue.size();state_->queue.clear();state_->stats.queued=0;
    }
    state_->changed.notify_all();if(state_->thread.joinable())state_->thread.join();
}
bool worker::enqueue_output_tags(const output_job & job,std::string * error) noexcept {
    if(!state_){++unavailable_refusals_;error_to(error,"derived worker unavailable");return false;}
    try {
        std::lock_guard<std::mutex> lock(state_->mutex);
        if(!job.id || !job.archive_root.is_absolute() || job.branch.empty() || job.output_source_id.size()!=68 ||
                job.output_json_pointer.size()>1024 || job.operation_id.empty() || job.operation_id.size()>256 ||
                job.status.empty() || job.status.size()>64 || job.choice_index>4096 || !job.quota_bytes ||
                (job.visible_completed && job.status!="unknown" && job.status!="completed") ||
                job.exact_visible_utf8.size()>job.tag_limits.max_output_bytes || job.tag_limits.max_output_bytes>512*1024 ||
                job.tag_limits.max_fields>64 || job.tag_limits.max_source_json_bytes>4*1024*1024 ||
                job.tag_limits.max_total_text_bytes>512*1024 || !job.tag_limits.min_match_bytes || job.tag_limits.min_match_bytes>256 ||
                !job.tag_limits.max_work || job.tag_limits.max_work>128*1024*1024 ||
                !job.tag_limits.max_spans || job.tag_limits.max_spans>16384 ||
                job.visible_source_ids.size()+job.retrieved_source_ids.size()>state_->limits.max_source_ids)
            {++state_->stats.refused;error_to(error,"derived job admission refused");return false;}
        for(const auto * list:{&job.visible_source_ids,&job.retrieved_source_ids})for(const auto & source:*list)
            if(source.size()!=68){++state_->stats.refused;error_to(error,"derived source ID admission refused");return false;}
        const size_t bytes=job_bytes(job);
        if(state_->stopping.load() || state_->queue.size()+state_->stats.in_flight>=state_->limits.max_jobs ||
                bytes>state_->limits.max_pending_bytes-state_->stats.pending_bytes)
            {++state_->stats.refused;error_to(error,"derived queue capacity refused");return false;}
        state_->queue.push_back({job,bytes});state_->stats.pending_bytes+=bytes;++state_->stats.accepted;state_->stats.queued=state_->queue.size();
        if(error)error->clear();state_->changed.notify_one();return true;
    }catch(...){++unavailable_refusals_;error_to(error,"derived enqueue failed");return false;}
}
telemetry worker::snapshot() const {
    if(!state_){telemetry out;out.refused=unavailable_refusals_.load();out.last_error="derived worker unavailable";return out;}
    std::lock_guard<std::mutex> lock(state_->mutex);auto out=state_->stats;out.refused+=unavailable_refusals_.load();return out;
}
void worker::record_refusal(const std::string & reason) noexcept {
    if(!state_){++unavailable_refusals_;return;}
    try{std::lock_guard<std::mutex> lock(state_->mutex);++state_->stats.refused;state_->stats.last_error=reason.substr(0,256);}
    catch(...){++unavailable_refusals_;}
}
worker & runtime_worker() {static worker instance;return instance;}
bool worker::wait_idle_for_tests(std::chrono::milliseconds timeout) {
    if(!state_)return true;
    std::unique_lock<std::mutex> lock(state_->mutex);
    return state_->changed.wait_for(lock,timeout,[&]{return state_->queue.empty() && !state_->stats.in_flight;});
}
}
