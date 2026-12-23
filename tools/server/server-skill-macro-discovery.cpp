#include "server-skill-macro-discovery.h"
#include "hash/hash.h"
#include "nlohmann/json.hpp"
#include "server-agent-safety.h"
#include "server-skill-measurement-receipts.h"
#include "server-workspace-index.h"
#include <algorithm>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace server_skill_macro_discovery {
namespace {
constexpr size_t max_bytes = 256 * 1024;
constexpr const char * trajectory_kind = "skill_macro_trajectory_v1";
constexpr const char * observation_kind = "skill_macro_native_execution_v1";
constexpr const char * catalog_kind = "skill_macro_candidate_v1";
constexpr const char * summary_kind = "skill_macro_candidate_summary_v1";
struct observer_slot {
    std::mutex mu;
    candidate_observer callback;
};
observer_slot & candidate_observers() {
    // The singleton host may clear this during static destruction, after the
    // worker's own static destructor. Keep this tiny process-lifetime barrier
    // alive; clearing releases every captured callback before host teardown.
    static auto * const value=new observer_slot;
    return *value;
}
server_memory_archive::identity catalog_identity(const std::string & profile) {
    return {profile,"runtime-skill-macro-catalog-v1","main"};
}
std::string digest(const std::string & s) { return hash_sha256_hex(s.data(), s.size()); }
bool hex(const std::string & s) { return s.size()==64 && s.find_first_not_of("0123456789abcdef")==std::string::npos; }
json scope_json(const scope & s) {
    if(s.skill.empty() || s.skill.size()>128 || !hex(s.skill_revision_sha256) || !hex(s.tool_schema_sha256) ||
            s.allowed_tools.empty() || s.allowed_tools.size()>64) throw std::runtime_error("invalid discovery scope");
    return {{"skill",s.skill},{"skill_revision_sha256",s.skill_revision_sha256},
            {"tool_schema_sha256",s.tool_schema_sha256},{"allowed_tools",s.allowed_tools}};
}
json parse(const std::string & s) {
    std::vector<std::set<std::string>> keys;
    const auto parsed=nlohmann::json::parse(s,[&](int,nlohmann::json::parse_event_t event,nlohmann::json & value) {
        if(event==nlohmann::json::parse_event_t::object_start)keys.emplace_back();
        if(event==nlohmann::json::parse_event_t::key && !keys.back().insert(value.get<std::string>()).second)
            throw std::runtime_error("duplicate JSON argument key");
        if(event==nlohmann::json::parse_event_t::object_end)keys.pop_back();
        return true;
    });
    return json::parse(parsed.dump());
}
bool literal(const json & v) {
    if(v.is_string()) { const auto s=v.get<std::string>();return s.empty() || s.front()!='$'; }
    if(v.is_object() || v.is_array())for(const auto & child:v)if(!literal(child))return false;
    return true;
}
json load(server_memory_archive::archive & a,const server_memory_archive::identity & id,
        const std::string & branch,const std::string & source) {
    json out;std::string error;
    if(source.empty() || !a.get_json_bounded(id,branch,source,max_bytes,out,error))
        throw std::runtime_error("unverified archive source: "+error);
    return out;
}
void field(std::string & material,const std::string & s) { material+=std::to_string(s.size())+":"+s; }
json native_observation(server_memory_archive::archive & a,const server_memory_archive::identity & id,
        const std::string & source,const std::string & tool,const json & args,const json & receipt) {
    std::string kind,error;bool found=false,visible=false;
    if(!a.get_source_kind(id,id.branch_id,source,kind,found,visible,error) || !found || !visible || kind!=observation_kind)
        throw std::runtime_error("not a branch-visible native execution observation");
    const auto observed=load(a,id,id.branch_id,source);
    if(observed.value("schema",std::string())!=observation_kind || observed.at("profile_id")!=id.profile_id ||
            observed.at("conversation_id")!=id.conversation_id || observed.at("branch_id")!=id.branch_id ||
            observed.at("tool")!=tool || parse(observed.at("wire_args").dump())!=args ||
            observed.at("receipt_sha256")!=receipt.at("receipt_sha256") ||
            observed.at("request_sha256")!=receipt.at("request_sha256") || observed.at("file_sha256")!=receipt.at("file_sha256") ||
            observed.at("result_sha256")!=receipt.at("result_sha256"))throw std::runtime_error("native execution binding mismatch");
    return observed;
}
json verify_chain(server_memory_archive::archive & a,const server_memory_archive::identity & id,
        const std::string & branch,const scope & scoped,const std::vector<std::string> & sources,
        const argument_validator & validate,
        const std::vector<server_tool_replay::replay_receipt> * fresh=nullptr,
        const std::vector<std::string> * native_sources=nullptr) {
    if(!validate || sources.empty() || sources.size()>128 || id.branch_id!=branch)
        throw std::runtime_error("invalid host trajectory input");
    std::set<std::string> unique;size_t bytes=0;
    for(const auto & source:sources) {
        if(!unique.insert(source).second)throw std::runtime_error("duplicate original source");
        bytes+=load(a,id,branch,source).dump().size();
        if(bytes>max_bytes)throw std::runtime_error("trajectory source budget exceeded");
    }
    std::vector<server_working_state_v2::activity_entry> activity;std::string error;
    if(!server_working_state_v2::derive_activity_for_sources(a,id,branch,sources,activity,error))
        throw std::runtime_error("canonical activity verification failed: "+error);
    json steps=json::array(),refs=json::array();std::set<std::string> seen_calls,seen_receipts;
    for(const auto & call:activity) {
        if(call.kind!=server_working_state_v2::activity_kind::tool_call)continue;
        if(!seen_calls.insert(call.call_id).second || call.call_id.empty() ||
                call.status!="result_received" || call.result_is_error || call.result_source_id.empty() ||
                !scoped.allowed_tools.count(call.tool_name))throw std::runtime_error("uncompleted, duplicate or denied call");
        const server_working_state_v2::activity_entry * completed=nullptr;
        for(const auto & result:activity)if(result.kind==server_working_state_v2::activity_kind::tool_result &&
                result.call_id==call.call_id && result.call_source_id==call.call_source_id &&
                result.result_source_id==call.result_source_id) {
            if(completed)throw std::runtime_error("ambiguous completed result");
            completed=&result;
        }
        if(!completed || completed->status!="result_received" || completed->result_is_error ||
                completed->replay_receipt_source_id.empty() || !seen_receipts.insert(completed->replay_receipt_source_id).second)
            throw std::runtime_error("missing fresh execution receipt");
        const json args=parse(call.value_utf8);
        if(!args.is_object() || !literal(args) || !validate(call.tool_name,args,error))
            throw std::runtime_error("actual tool arguments refused: "+error);
        const json event=load(a,id,branch,completed->replay_receipt_source_id);
        const std::string schema=event.value("schema",std::string());
        if((schema!="read_only_tool_replay_v1" && schema!="read_only_tool_replay_v2") ||
                event.value("profile_id",std::string())!=id.profile_id ||
                event.value("conversation_id",std::string())!=id.conversation_id ||
                event.value("branch_id",std::string())!=branch ||
                event.value("tool_name",std::string())!=call.tool_name || !event.value("result_success",false))
            throw std::runtime_error("receipt scope or success mismatch");
        const json & receipt=event.at("receipt");
        const std::string result_bytes=event.at("result_bytes").get<std::string>();
        std::string material="read_only_tool_receipt_v1";
        for(const auto & key:{"request_sha256","file_sha256","result_sha256"}) {
            const auto value=receipt.at(key).get<std::string>();
            if(!hex(value))throw std::runtime_error("invalid receipt hash");
            field(material,value);
        }
        field(material,"1");
        if(receipt.value("schema",std::string())!="read_only_tool_receipt_v1" ||
                !receipt.value("replayable",false) || receipt.value("replayed",true) ||
                receipt.value("receipt_sha256",std::string())!=digest(material) ||
                receipt.at("receipt_sha256")!=completed->replay_receipt_sha256 ||
                receipt.at("result_sha256")!=digest(result_bytes) ||
                receipt.at("file_sha256")!=event.at("file_sha256"))throw std::runtime_error("unverified native execution receipt");
        if(fresh) {
            if(steps.size()>=fresh->size())throw std::runtime_error("missing live dispatcher provenance");
            const auto & live=(*fresh)[steps.size()];
            if(live.replayed || !live.replayable || live.source_id!=completed->replay_receipt_source_id ||
                    live.receipt_sha256!=completed->replay_receipt_sha256 ||
                    live.request_sha256!=receipt.at("request_sha256").get<std::string>() || live.file_sha256!=receipt.at("file_sha256").get<std::string>() ||
                    live.result_sha256!=receipt.at("result_sha256").get<std::string>())throw std::runtime_error("execution was replayed or lacks live provenance");
        }
        material=schema=="read_only_tool_replay_v2"?"tool_replay_v2":"tool_replay_v1";
        for(const auto & key:{"profile_id","conversation_id","branch_id","tool_name","arguments_bytes",
                "canonical_path","file_sha256","workspace_root","context_bytes"})field(material,event.at(key).get<std::string>());
        if(receipt.at("request_sha256")!=digest(material))throw std::runtime_error("receipt request digest mismatch");
        const json envelope=parse(event.at("arguments_bytes").get<std::string>());
        json recorded_args=envelope;
        std::string native_source,native_sha;
        if(native_sources) {
            if(steps.size()>=native_sources->size())throw std::runtime_error("missing native execution observation");
            native_source=(*native_sources)[steps.size()];
            const auto observed=native_observation(a,id,native_source,call.tool_name,args,receipt);
            if(observed.at("receipt_source_id")!=completed->replay_receipt_source_id)
                throw std::runtime_error("native observation names another receipt");
            recorded_args=parse(observed.at("wire_args").dump());native_sha=digest(observed.dump());
        }
        if(envelope.contains("native_wire_params_bytes")) {
            recorded_args=parse(envelope.at("native_wire_params_bytes").get<std::string>());
            const json wire=parse(envelope.at("native_wire_request_bytes").get<std::string>());
            if(wire.value("tool",std::string())!=call.tool_name || wire.at("params")!=recorded_args)
                throw std::runtime_error("wire arguments mismatch");
        }
        if(recorded_args!=args || result_bytes!=completed->value_utf8)
            throw std::runtime_error("receipt does not bind actual call/result bytes");
        const json raw_call=load(a,id,branch,call.call_source_id),raw_result=load(a,id,branch,call.result_source_id);
        steps.push_back({{"tool",call.tool_name},{"args",args}});
        refs.push_back({{"call_id",call.call_id},{"call_source_id",call.call_source_id},
                {"call_sha256",digest(raw_call.dump())},{"result_source_id",call.result_source_id},
                {"result_source_sha256",digest(raw_result.dump())},{"result_sha256",digest(result_bytes)},
                {"receipt_source_id",completed->replay_receipt_source_id},
                {"receipt_sha256",completed->replay_receipt_sha256},{"receipt_payload_sha256",digest(event.dump())},
                {"native_observation_source_id",native_source},{"native_observation_sha256",native_sha},
                {"workspace_root",event.at("workspace_root")},{"canonical_path",event.at("canonical_path")},
                {"dispatch_environment_sha256",digest(json::array({event.at("workspace_root"),event.at("canonical_path"),
                        event.at("context_bytes"),event.at("arguments_bytes")}).dump())},
                {"activity_record_sha256",completed->record_sha256}});
        if(steps.size()>16)throw std::runtime_error("macro chain exceeds step budget");
        if(steps.dump().size()>60*1024)throw std::runtime_error("macro literal byte budget exceeded");
    }
    if(fresh && fresh->size()!=steps.size())throw std::runtime_error("unmatched live execution receipts");
    if(native_sources && native_sources->size()!=steps.size())throw std::runtime_error("unmatched native execution observations");
    for(const auto & result:activity)if(result.kind==server_working_state_v2::activity_kind::tool_result &&
            !seen_calls.count(result.call_id))throw std::runtime_error("unpaired result in host turn");
    if(steps.size()<2)throw std::runtime_error("macro discovery requires at least two verified steps");
    return {{"steps",steps},{"execution_refs",refs},{"original_source_ids",sources}};
}
}
bool observe_native_execution(server_memory_archive::archive & a,const server_memory_archive::identity & id,
        const std::string & tool,const json & wire_args,const server_tool_replay::replay_receipt & receipt,
        std::string & source,std::string & error) {
    source.clear();error.clear();
    try {
        if(!id || tool.empty() || !wire_args.is_object() || wire_args.dump().size()>60*1024 ||
                receipt.replayed || !receipt.replayable)throw std::runtime_error("not a fresh native execution");
        const auto stored=load(a,id,id.branch_id,receipt.source_id);
        const auto & native=stored.at("receipt");
        if(stored.value("schema",std::string())!="read_only_tool_replay_v2" || stored.at("profile_id")!=id.profile_id ||
                stored.at("conversation_id")!=id.conversation_id || stored.at("branch_id")!=id.branch_id ||
                stored.at("tool_name")!=tool || !stored.value("result_success",false) ||
                native.at("receipt_sha256")!=receipt.receipt_sha256 || native.at("request_sha256")!=receipt.request_sha256 ||
                native.at("file_sha256")!=receipt.file_sha256 || native.at("result_sha256")!=receipt.result_sha256)
            throw std::runtime_error("native execution receipt differs from its archived result");
        const json payload={{"schema",observation_kind},{"profile_id",id.profile_id},{"conversation_id",id.conversation_id},
                {"branch_id",id.branch_id},{"tool",tool},{"wire_args",wire_args},{"receipt_source_id",receipt.source_id},
                {"receipt_sha256",receipt.receipt_sha256},{"request_sha256",receipt.request_sha256},
                {"file_sha256",receipt.file_sha256},{"result_sha256",receipt.result_sha256}};
        if(!a.append_auxiliary_event(id,id.branch_id,"tool",observation_kind,"verified",receipt.receipt_sha256,payload,source,error))return false;
        if(load(a,id,id.branch_id,source)!=payload)throw std::runtime_error("native execution observation already binds different wire arguments");
        return true;
    }catch(const std::exception & ex){error=ex.what();return false;}
}
std::string candidate_digest(const json & candidate) {
    json value=candidate;value.erase("candidate_sha256");return digest(nlohmann::json::parse(value.dump()).dump());
}
bool record_verified_turn(server_memory_archive::archive & a,const server_memory_archive::identity & id,
        const std::string & branch,const scope & scoped,const std::string & task,const std::string & turn,
        const std::vector<std::string> & sources,const std::vector<server_tool_replay::replay_receipt> & fresh,
        const argument_validator & validate,std::string & source,std::string & error) {
    source.clear();error.clear();
    try {
        if(task.empty() || turn.empty() || task.size()>256 || turn.size()>256)throw std::runtime_error("missing host task/turn identity");
        const json scoped_json=scope_json(scoped);
        json receipt={{"schema",trajectory_kind},{"scope",scoped_json},{"task_id",task},{"turn_id",turn},
                {"profile_id",id.profile_id},{"conversation_id",id.conversation_id},{"branch_id",branch},
                {"verified_chain",verify_chain(a,id,branch,scoped,sources,validate,&fresh)}};
        const std::string key=digest(receipt.dump());
        return a.append_auxiliary_event(id,branch,"tool",trajectory_kind,"verified",key,receipt,source,error);
    } catch(const std::exception & ex) { error=ex.what();return false; }
}
bool record_native_turn(server_memory_archive::archive & a,const server_memory_archive::identity & id,
        const scope & scoped,const std::string & task,const std::string & turn,const std::vector<std::string> & sources,
        const argument_validator & validate,std::string & source,std::string & error) {
    source.clear();error.clear();
    try {
        if(task.empty() || turn.empty() || task.size()>256 || turn.size()>256 || sources.empty() || sources.size()>128)
            throw std::runtime_error("invalid native turn identity or source count");
        size_t source_bytes=0;
        for(const auto & id_source:sources) {
            source_bytes+=load(a,id,id.branch_id,id_source).dump().size();
            if(source_bytes>max_bytes)throw std::runtime_error("native trajectory source budget exceeded");
        }
        std::vector<server_working_state_v2::activity_entry> activity;
        if(!server_working_state_v2::derive_activity_for_sources(a,id,id.branch_id,sources,activity,error))
            throw std::runtime_error(error);
        std::vector<server_memory_archive::auxiliary_event_record> observed;
        if(!a.get_recent_auxiliary_events_bounded(id,id.branch_id,observation_kind,64,64*1024,1024*1024,observed,error))
            throw std::runtime_error(error);
        std::vector<std::string> native_sources;
        for(const auto & call:activity) {
            if(call.kind!=server_working_state_v2::activity_kind::tool_call)continue;
            const server_working_state_v2::activity_entry * result=nullptr;
            for(const auto & item:activity)if(item.kind==server_working_state_v2::activity_kind::tool_result &&
                    item.call_id==call.call_id && item.result_source_id==call.result_source_id) {
                if(result)throw std::runtime_error("ambiguous native tool result");
                result=&item;
            }
            if(!result)throw std::runtime_error("missing native tool result");
            std::string matched;
            for(const auto & event:observed)if(event.payload.value("receipt_source_id",std::string())==result->replay_receipt_source_id) {
                if(!matched.empty())throw std::runtime_error("ambiguous native execution observation");
                matched=event.source_id;
            }
            if(matched.empty())throw std::runtime_error("missing fresh native execution observation");
            native_sources.push_back(matched);
        }
        const json verified=verify_chain(a,id,id.branch_id,scoped,sources,validate,nullptr,&native_sources);
        const json receipt={{"schema",trajectory_kind},{"scope",scope_json(scoped)},{"task_id",task},{"turn_id",turn},
                {"profile_id",id.profile_id},{"conversation_id",id.conversation_id},{"branch_id",id.branch_id},{"verified_chain",verified}};
        return a.append_auxiliary_event(id,id.branch_id,"tool",trajectory_kind,"verified",digest(receipt.dump()),receipt,source,error);
    }catch(const std::exception & ex){error=ex.what();return false;}
}
bool discover(server_memory_archive::archive & a,const server_memory_archive::identity & id,
        const std::string & branch,const scope & scoped,const std::vector<std::string> & ids,
        const argument_validator & validate,std::vector<json> & out,std::string & error) {
    if (id.branch_id != branch) {out.clear();error="trajectory branch mismatch";return false;}
    std::vector<trajectory_reference> refs;
    for (const auto & source : ids) refs.push_back({id, source});
    return discover_across_conversations(a, id.profile_id, scoped, refs, validate, out, error);
}
bool discover_across_conversations(server_memory_archive::archive & a,const std::string & profile_id,
        const scope & scoped,const std::vector<trajectory_reference> & refs,
        const argument_validator & validate,std::vector<json> & out,std::string & error) {
    out.clear();error.clear();
    try {
        if(profile_id.empty() || refs.size()>64)throw std::runtime_error("invalid profile or trajectory count budget exceeded");
        const json scoped_json=scope_json(scoped);
        std::map<std::string,std::vector<json>> groups;std::set<std::string> loaded;
        for(const auto & ref:refs) {
            const auto & id=ref.identity;
            const auto & branch=id.branch_id;
            const auto & source=ref.source_id;
            if(id.profile_id!=profile_id || id.conversation_id.empty() || branch.empty())
                throw std::runtime_error("trajectory belongs to another profile or invalid scope");
            if(!loaded.insert(json::array({id.conversation_id,branch,source}).dump()).second)continue;
            std::string kind;bool found=false,visible=false;
            if(!a.get_source_kind(id,branch,source,kind,found,visible,error) || !found || !visible || kind!=trajectory_kind)
                throw std::runtime_error("not a branch-visible trajectory receipt");
            const json receipt=load(a,id,branch,source);
            if(receipt.value("schema",std::string())!=trajectory_kind || receipt.at("scope")!=scoped_json ||
                    receipt.at("profile_id")!=id.profile_id || receipt.at("conversation_id")!=id.conversation_id ||
                    receipt.at("branch_id")!=branch)throw std::runtime_error("trajectory scope mismatch");
            std::vector<std::string> native_sources;
            for(const auto & execution:receipt.at("verified_chain").at("execution_refs")) {
                const auto native=execution.value("native_observation_source_id",std::string());
                if(!native.empty())native_sources.push_back(native);
            }
            const json verified=verify_chain(a,id,branch,scoped,receipt.at("verified_chain").at("original_source_ids").get<std::vector<std::string>>(),
                    validate,nullptr,native_sources.empty()?nullptr:&native_sources);
            if(verified!=receipt.at("verified_chain"))throw std::runtime_error("trajectory evidence changed");
            json evidence={{"trajectory_source_id",source},{"trajectory_sha256",digest(receipt.dump())},
                    {"profile_id",id.profile_id},{"conversation_id",id.conversation_id},{"branch_id",branch},
                    {"task_id",receipt.at("task_id")},{"turn_id",receipt.at("turn_id")},{"verified_chain",verified}};
            json environments=json::array();
            for(const auto & execution:verified.at("execution_refs"))environments.push_back(execution.at("dispatch_environment_sha256"));
            groups[json::array({verified.at("steps"),environments}).dump()].push_back(std::move(evidence));
        }
        for(auto & pair:groups) {
            auto & evidence=pair.second;
            std::sort(evidence.begin(),evidence.end(),[](const json & x,const json & y){return x.dump()<y.dump();});
            std::set<std::string> tasks,turns,executions;json admitted=json::array();
            for(const auto & item:evidence) {
                const auto task=item.at("task_id").get<std::string>(),turn=item.at("turn_id").get<std::string>();
                const auto scoped_key=[&](const std::string & key) {
                    return json::array({item.at("conversation_id"),item.at("branch_id"),key}).dump();
                };
                if(task.empty() || turn.empty() || tasks.count(scoped_key(task)) || turns.count(scoped_key(turn)))continue;
                bool duplicate=false;
                for(const auto & ref:item.at("verified_chain").at("execution_refs"))
                    if(executions.count(ref.at("receipt_sha256").get<std::string>()) ||
                            executions.count(scoped_key(ref.at("result_source_id").get<std::string>())))duplicate=true;
                if(duplicate)continue;
                tasks.insert(scoped_key(task));turns.insert(scoped_key(turn));
                for(const auto & ref:item.at("verified_chain").at("execution_refs")) {
                    executions.insert(ref.at("receipt_sha256").get<std::string>());
                    executions.insert(scoped_key(ref.at("result_source_id").get<std::string>()));
                }
                admitted.push_back(item);
            }
            if(admitted.size()<2)continue;
            json candidate={{"schema","skill_macro_candidate_v1"},{"scope",scoped_json},{"steps",parse(pair.first).at(0)},
                    {"evidence",admitted},{"independent_successes",admitted.size()},{"requires_review",true},
                    {"execution_policy","revalidate_current_manifest_schema_and_capability_each_step"}};
            candidate["candidate_sha256"]=candidate_digest(candidate);out.push_back(std::move(candidate));
            if(out.size()>32)throw std::runtime_error("candidate count budget exceeded");
        }
        return true;
    } catch(const std::exception & ex) { out.clear();error=ex.what();return false; }
}
bool stage_catalog_candidates(server_memory_archive::archive & a,const scope & scoped,const trajectory_reference & ref,
        const argument_validator & validate,std::vector<json> & out,std::string & error) {
    out.clear();error.clear();
    try {
        const auto catalog=catalog_identity(ref.identity.profile_id);
        std::vector<json> isolated;
        if(!discover_across_conversations(a,ref.identity.profile_id,scoped,{ref},validate,isolated,error))return false;
        const auto kind=std::string("skill_macro_catalog_ref_v1:")+digest(scope_json(scoped).dump());
        const json payload={{"conversation_id",ref.identity.conversation_id},{"branch_id",ref.identity.branch_id},
                {"source_id",ref.source_id}};
        std::string reference_source;
        if(!a.append_auxiliary_event(catalog,catalog.branch_id,"tool",kind,"verified",digest(payload.dump()),payload,reference_source,error))return false;
        std::vector<server_memory_archive::auxiliary_event_record> records;
        if(!a.get_recent_auxiliary_events_bounded(catalog,catalog.branch_id,kind,64,4096,256*1024,records,error))return false;
        std::vector<trajectory_reference> references;
        for(const auto & record:records) {
            const auto & value=record.payload;
            references.push_back({{catalog.profile_id,value.at("conversation_id").get<std::string>(),
                    value.at("branch_id").get<std::string>()},value.at("source_id").get<std::string>()});
        }
        if(!discover_across_conversations(a,catalog.profile_id,scoped,references,validate,out,error))return false;
        for(const auto & candidate:out) {
            std::string staged;
            if(!a.append_auxiliary_event(catalog,catalog.branch_id,"tool",catalog_kind,"review_pending",
                    candidate.at("candidate_sha256").get<std::string>(),candidate,staged,error))return false;
            const json summary={{"schema",summary_kind},{"scope",candidate.at("scope")},{"steps",candidate.at("steps")},
                    {"independent_successes",candidate.at("independent_successes")},{"candidate_sha256",candidate.at("candidate_sha256")},
                    {"candidate_source_id",staged},{"catalog_conversation_id",catalog.conversation_id},
                    {"catalog_branch_id",catalog.branch_id},{"requires_review",true}};
            std::string summary_source;
            if(!a.append_auxiliary_event(catalog,catalog.branch_id,"tool",summary_kind,"review_pending",
                    candidate.at("candidate_sha256").get<std::string>(),summary,summary_source,error))return false;
        }
        return true;
    }catch(const std::exception & ex){out.clear();error=ex.what();return false;}
}
bool list_catalog_candidates(server_memory_archive::archive & a,const std::string & profile,std::vector<json> & out,std::string & error) {
    out.clear();error.clear();
    try {
        const auto catalog=catalog_identity(profile);
        std::vector<server_memory_archive::auxiliary_event_record> records;
        if(!a.get_recent_auxiliary_events_bounded(catalog,catalog.branch_id,summary_kind,32,128*1024,4*1024*1024,records,error))return false;
        for(const auto & record:records) {
            if(record.payload.at("schema")!=summary_kind ||
                    !hex(record.payload.at("candidate_sha256").get<std::string>()) ||
                    record.payload.at("catalog_conversation_id")!=catalog.conversation_id ||
                    record.payload.at("catalog_branch_id")!=catalog.branch_id)throw std::runtime_error("invalid staged macro candidate summary");
            out.push_back(record.payload);
        }
        return true;
    }catch(const std::exception & ex){out.clear();error=ex.what();return false;}
}

bool read_catalog_candidate(server_memory_archive::archive & a,const std::string & profile,const std::string & source,
        const std::string & expected,json & candidate,std::string & error) {
    candidate={};error.clear();
    try {
        if(profile.empty() || !hex(expected))throw std::runtime_error("invalid reviewed macro identity");
        const auto catalog=catalog_identity(profile);
        std::string kind;bool found=false,visible=false;
        if(!a.get_source_kind(catalog,catalog.branch_id,source,kind,found,visible,error) || !found || !visible || kind!=catalog_kind)
            throw std::runtime_error("not a profile-visible staged macro candidate");
        if(!a.get_json_bounded(catalog,catalog.branch_id,source,8*1024*1024,candidate,error))return false;
        if(candidate.value("schema",std::string())!=catalog_kind || candidate.at("candidate_sha256")!=expected ||
                candidate_digest(candidate)!=expected)throw std::runtime_error("macro candidate digest differs");
        return true;
    }catch(const std::exception & ex){candidate={};error=ex.what();return false;}
}

bool approve_catalog_candidate(server_memory_archive::archive & a,const std::string & profile,const std::string & source,
        const std::string & expected,const server_workspace_index::SkillRegistry & skills,const std::string & name,
        const std::string & reviewer,const std::string & note,const std::string & current_schema,const std::string & workspace,
        const argument_validator & validate,size_t max_bytes,json & result,std::string & error) {
    namespace fs=std::filesystem;
    namespace durable=server_skill_storage;
    result={{"ok",false},{"published",false}};error.clear();
    try {
        if(name.empty() || name.size()>128 || name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")!=std::string::npos ||
                reviewer.empty() || reviewer.size()>128 || note.empty() || note.size()>1024 || max_bytes>4*1024*1024)
            throw std::runtime_error("invalid macro name or review identity");
        json candidate;
        if(!read_catalog_candidate(a,profile,source,expected,candidate,error))return false;
        const auto & stored=candidate.at("scope");
        scope scoped{stored.at("skill").get<std::string>(),stored.at("skill_revision_sha256").get<std::string>(),
                stored.at("tool_schema_sha256").get<std::string>(),stored.at("allowed_tools").get<std::set<std::string>>()};
        if(scoped.tool_schema_sha256!=current_schema)throw std::runtime_error("current native tool schemas differ from reviewed candidate");
        server_workspace_index::SkillEntry entry;
        if(!skills.get_skill(scoped.skill,entry))throw std::runtime_error("reviewed skill is not installed");
        std::vector<trajectory_reference> refs;
        for(const auto & evidence:candidate.at("evidence")) {
            refs.push_back({{evidence.at("profile_id").get<std::string>(),evidence.at("conversation_id").get<std::string>(),
                    evidence.at("branch_id").get<std::string>()},evidence.at("trajectory_source_id").get<std::string>()});
            for(const auto & execution:evidence.at("verified_chain").at("execution_refs")) {
                std::error_code ec;
                if(!fs::equivalent(fs::u8path(workspace),fs::u8path(execution.at("workspace_root").get<std::string>()),ec) || ec)
                    throw std::runtime_error("reviewed native dispatch workspace differs");
            }
        }
        std::vector<json> verified;
        if(!discover_across_conversations(a,profile,scoped,refs,validate,verified,error))return false;
        if(std::none_of(verified.begin(),verified.end(),[&](const json & item){return item.at("candidate_sha256")==expected;}))
            throw std::runtime_error("reviewed macro evidence changed");
        const fs::path skill_root=fs::u8path(entry.root_dir);
        durable::writer_lock lock(skill_root);
        server_workspace_index::SkillRegistry current_catalog;
        server_workspace_index::SkillEntry current;
        const auto revision=server_skill_measurement_receipts::skill_revision(skill_root);
        if(!current_catalog.register_skill_dir(entry.root_dir,&error) || !current_catalog.get_skill(scoped.skill,current) ||
                std::set<std::string>(current.manifest.required_tools.begin(),current.manifest.required_tools.end())!=scoped.allowed_tools)
            throw std::runtime_error("reviewed skill manifest differs");
        const fs::path macro_path=skill_root/"macros.json";
        json document={{"macros",json::object()}};
        if(fs::exists(macro_path))document=parse(durable::read(macro_path,max_bytes));
        if(!document.at("macros").is_object())throw std::runtime_error("installed macro file is invalid");
        const json review={{"candidate_sha256",expected},{"candidate_source_id",source},{"profile_id",profile},
                {"reviewer",reviewer},{"note",note},{"prior_skill_revision_sha256",scoped.skill_revision_sha256},
                {"skill_body_revision_sha256",server_skill_measurement_receipts::skill_revision(skill_root,false)},
                {"workspace_root",fs::canonical(fs::u8path(workspace)).u8string()},
                {"tool_schema_sha256",scoped.tool_schema_sha256}};
        const json definition={{"description","Reviewed tool chain for "+scoped.skill},{"steps",candidate.at("steps")},{"review",review}};
        const bool exists=document.at("macros").contains(name);
        if(exists && parse(document.at("macros").at(name).dump())!=parse(definition.dump()))
            throw std::runtime_error("macro name already has another definition");
        if(!exists && revision!=scoped.skill_revision_sha256)throw std::runtime_error("installed skill revision changed since discovery");
        document["macros"][name]=definition;
        const std::string bytes=document.dump(2)+"\n";
        if(bytes.size()>max_bytes)throw std::runtime_error("reviewed definition exceeds the configured macro file budget");
        const auto catalog=catalog_identity(profile);
        const json decision={{"schema","skill_macro_review_v1"},{"skill",scoped.skill},{"name",name},{"review",review},{"definition",definition}};
        std::string intent;
        const auto decision_key=digest(decision.dump());
        if(!a.append_auxiliary_event(catalog,catalog.branch_id,"tool","skill_macro_review_v1","approved",decision_key,decision,intent,error))return false;
        if(!exists) {
            if(server_skill_measurement_receipts::skill_revision(skill_root)!=revision)throw std::runtime_error("installed skill changed during review");
            durable::write_atomic(macro_path,bytes);
            if(durable::read(macro_path,max_bytes)!=bytes)throw std::runtime_error("published macro readback differs");
        }
        result={{"ok",true},{"published",true},{"already_published",exists},{"skill",scoped.skill},{"macro",name},
                {"candidate_sha256",expected},{"review_source_id",intent}};
        return true;
    }catch(const std::exception & ex){error=ex.what();return false;}
}

namespace {
struct completed_turn_job {
    std::filesystem::path archive_root;
    uint64_t quota = 0, reserve = 0;
    server_memory_archive::identity id;
    std::vector<std::string> sources;
    std::string task, turn, key;
    std::map<std::string, nlohmann::json> schemas;
    struct skill_scope {
        std::string name, root;
        std::set<std::string> tools;
    };
    std::vector<skill_scope> skills;
};

class catalog_worker {
public:
    ~catalog_worker() {
        { std::lock_guard<std::mutex> lock(mu_); stopping_ = true; }
        wake_.notify_all();
        if (worker_.joinable()) worker_.join();
    }
    bool enqueue(completed_turn_job job) {
        std::lock_guard<std::mutex> lock(mu_);
        if (keys_.count(job.key)) return true;
        if (stopping_ || jobs_.size() >= 32) return false;
        if (!worker_.joinable()) worker_ = std::thread([this] { run(); });
        keys_.insert(job.key);
        jobs_.push_back(std::move(job));
        wake_.notify_one();
        return true;
    }
private:
    void run() {
        for (;;) {
            completed_turn_job job;
            {
                std::unique_lock<std::mutex> lock(mu_);
                wake_.wait(lock, [&] { return stopping_ || !jobs_.empty(); });
                if (stopping_) return;
                job = std::move(jobs_.front());
                jobs_.pop_front();
            }
            try {
                server_memory_archive::archive archive(job.archive_root, job.quota, job.reserve);
                const auto validate = [&](const std::string & tool, const json & args, std::string & error) {
                    const auto found = job.schemas.find(tool);
                    if (found != job.schemas.end()) {
                        auto schema=found->second;
                        const auto strip_annotations=[](const auto & self,nlohmann::json & node)->void {
                            if(node.is_object()) {node.erase("x-rdna-domain");node.erase("x-rdna-mode");}
                            if(node.is_structured())for(auto & item:node)self(self,item);
                        };
                        strip_annotations(strip_annotations,schema);
                        if(server_agent_safety::validate_tool_args_strict(schema,nlohmann::json::parse(args.dump())).valid)return true;
                    }
                    error = "native macro arguments failed the captured tool schema";
                    return false;
                };
                const auto schema_hash = digest(nlohmann::json(job.schemas).dump());
                for (const auto & skill : job.skills) {
                    try {
                        std::string trajectory_source,error;
                        const auto revision=server_skill_measurement_receipts::skill_revision(skill.root);
                        server_workspace_index::SkillRegistry current_catalog;
                        server_workspace_index::SkillEntry current;
                        if(!current_catalog.register_skill_dir(skill.root,&error) || !current_catalog.get_skill(skill.name,current))continue;
                        const std::set<std::string> allowed(current.manifest.required_tools.begin(),current.manifest.required_tools.end());
                        if(allowed!=skill.tools || server_skill_measurement_receipts::skill_revision(skill.root)!=revision)continue;
                        scope scoped{skill.name,revision,schema_hash,allowed};
                        if (!record_native_turn(archive,job.id,scoped,job.task,job.turn,job.sources,validate,trajectory_source,error)) continue;
                        std::vector<json> candidates;
                        if(stage_catalog_candidates(archive,scoped,{job.id,trajectory_source},validate,candidates,error) && !candidates.empty()) {
                            std::vector<json> summaries;
                            if(list_catalog_candidates(archive,job.id.profile_id,summaries,error)) {
                                for(const auto & candidate:candidates) {
                                    for(const auto & summary:summaries) {
                                        if(summary.at("candidate_sha256")!=candidate.at("candidate_sha256"))continue;
                                        auto & observers=candidate_observers();
                                        std::lock_guard<std::mutex> lock(observers.mu);
                                        if(observers.callback)observers.callback(archive,job.id.profile_id,
                                                summary.at("candidate_source_id").get<std::string>(),
                                                summary.at("candidate_sha256").get<std::string>());
                                        break;
                                    }
                                }
                            }
                        }
                    } catch (const std::exception &) {
                        // Derived discovery is optional; originals and execution
                        // observations remain durable even if a candidate fails.
                    }
                }
            } catch (const std::exception &) {
                // Never interrupt chat inference because discovery failed.
            }
            std::lock_guard<std::mutex> lock(mu_);
            completed_.push_back(job.key);
            if (completed_.size() > 128) {
                keys_.erase(completed_.front());
                completed_.pop_front();
            }
        }
    }
    std::mutex mu_;
    std::condition_variable wake_;
    std::deque<completed_turn_job> jobs_;
    std::set<std::string> keys_;
    std::deque<std::string> completed_;
    bool stopping_ = false;
    std::thread worker_;
};
}

void set_candidate_observer(candidate_observer callback) {
    auto & slot=candidate_observers();
    std::lock_guard<std::mutex> lock(slot.mu);
    slot.callback=std::move(callback);
}

bool enqueue_completed_turn(const server_memory_archive::archive & archive,const server_memory_archive::identity & id,
        const std::vector<std::string> & sources,const json & messages,const json & tools,
        const server_workspace_index::SkillRegistry & catalog) {
    try {
        if(!id || !messages.is_array() || messages.size()!=sources.size() || messages.size()<4 ||
                messages.back().value("role",std::string())!="user" || !tools.is_array())return false;
        const size_t end=messages.size()-1;
        if(messages[end-1].value("role",std::string())!="assistant" ||
                !messages[end-1].value("tool_calls",json::array()).empty())return false;
        size_t start=end-1;
        while(start>0 && messages[start].value("role",std::string())!="user" && end-start<128)--start;
        if(messages[start].value("role",std::string())!="user" || end-start>128)return false;
        std::set<std::string> names;size_t count=0;
        for(size_t i=start;i<end;++i) {
            const auto calls=messages[i].value("tool_calls",json::array());
            if(!calls.is_array())continue;
            for(const auto & call:calls) {
                const auto name=call.at("function").at("name").get<std::string>();
                if(name.empty() || ++count>16)return false;
                names.insert(name);
            }
        }
        if(count<2)return false;
        completed_turn_job job;
        job.archive_root=archive.root();job.quota=archive.quota_bytes();job.reserve=archive.reserve_bytes();job.id=id;
        job.sources.assign(sources.begin()+start,sources.begin()+end);
        job.task=sources[start];job.turn=sources[end-1];
        for(const auto & definition:tools) {
            if(!definition.contains("function"))continue;
            const auto & fn=definition.at("function");
            const auto name=fn.value("name",std::string());
            if(!names.count(name))continue;
            if(!fn.contains("parameters") || !fn.at("parameters").is_object() || job.schemas.count(name))return false;
            job.schemas.emplace(name,nlohmann::json::parse(fn.at("parameters").dump()));
        }
        if(job.schemas.size()!=names.size() || nlohmann::json(job.schemas).dump().size()>256*1024)return false;
        for(const auto & name:catalog.list_skill_names()) {
            server_workspace_index::SkillEntry entry;
            if(!catalog.get_skill(name,entry))continue;
            std::set<std::string> allowed(entry.manifest.required_tools.begin(),entry.manifest.required_tools.end());
            if(!std::includes(allowed.begin(),allowed.end(),names.begin(),names.end()))continue;
            job.skills.push_back({name,entry.root_dir,std::move(allowed)});
        }
        if(job.skills.empty())return false;
        job.key=digest(json::array({id.profile_id,id.conversation_id,id.branch_id,job.task,job.turn,
                nlohmann::json(job.schemas).dump()}).dump());
        static catalog_worker worker;
        return worker.enqueue(std::move(job));
    }catch(const std::exception &){return false;}
}
}
