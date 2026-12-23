#include "server-compaction-admission.h"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <stdexcept>

namespace fs = std::filesystem;
using json = server_memory_archive::json;
using tracker = server_compaction_admission;
static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) { std::fprintf(stderr,"line %d: %s\n",__LINE__,#x); throw std::runtime_error("check failed"); } } while(0)

static tracker::key request(const std::string & suffix = "0") {
    return {"profile", "chat", "branch", "request-" + suffix, "receipt-" + suffix};
}
static json receipt(const tracker::key & key) {
    return {{"profile_id",key.profile_id},{"conversation_id",key.conversation_id},
        {"branch_id",key.branch_id},{"request_operation_id",key.request_operation_id},
        {"receipt_key",key.receipt_key}};
}
static tracker::refusal refusal() {
    tracker::refusal out;
    out.stage="shared_workspace";out.reason="memory_pressure";out.candidate="rolling";
    out.available_memory_bytes=0;out.required_memory_bytes=4096;
    out.available_workspace_bytes=0;out.required_workspace_bytes=8192;
    out.payload_bytes=8388608;out.observed_us=123456;
    return out;
}
static bool persist_ok(const tracker::key &,uint64_t sequence,const json &,
        const std::string &,std::string & source,std::string & error) {
    source="source-"+std::to_string(sequence);error.clear();return true;
}

int main() {
    try {
        tracker admissions;
        const auto key=request();
        std::string error;
        CHECK(admissions.record(key,refusal(),persist_ok,error));
        auto status=receipt(key);
        CHECK(admissions.merge(key,status,error));
        const auto & event=status.at("ram_admission_refusal").at("events").at(0);
        CHECK(event.at("available_memory_bytes")==0);
        CHECK(event.at("required_memory_bytes")==4096);
        CHECK(event.at("available_workspace_bytes")==0);
        CHECK(event.at("observed_us")==123456);
        CHECK(event.at("persisted")==true);
        CHECK(event.at("source_id")=="source-0");
        CHECK(admissions.record(key,refusal(),persist_ok,error));
        CHECK(admissions.merge(key,status,error));
        CHECK(status.at("ram_admission_refusal").at("count")==2);
        const auto durable_status=status;
        admissions.retire(key);
        auto retry=receipt(key);
        CHECK(admissions.merge(key,retry,error));
        CHECK(retry.at("ram_admission_refusal").is_null());
        CHECK(tracker::reuse_persisted_receipt(key,retry,durable_status,retry,error));
        CHECK(retry==durable_status);
        auto conflict=retry;conflict["generated_tokens"]=999;
        auto preserved=retry;
        CHECK(!tracker::reuse_persisted_receipt(key,conflict,durable_status,preserved,error));
        CHECK(preserved==durable_status);
        conflict=durable_status;conflict["branch_id"]="another-branch";
        CHECK(!tracker::reuse_persisted_receipt(key,conflict,durable_status,preserved,error));
        CHECK(admissions.record(key,refusal(),persist_ok,error));
        CHECK(tracker::dedupe_key(key,0)!=tracker::dedupe_key(key,1));
        for (int field=0;field<5;++field) {
            auto foreign=key;
            switch(field) {
                case 0: foreign.profile_id+="x";break;
                case 1: foreign.conversation_id+="x";break;
                case 2: foreign.branch_id+="x";break;
                case 3: foreign.request_operation_id+="x";break;
                case 4: foreign.receipt_key+="x";break;
            }
            auto clean=receipt(foreign);
            CHECK(admissions.merge(foreign,clean,error));
            CHECK(clean.at("ram_admission_refusal").is_null());
            CHECK(tracker::dedupe_key(foreign,0)!=tracker::dedupe_key(key,0));
            CHECK(!admissions.merge(foreign,status,error));
        }
        auto invalid=refusal();invalid.available_memory_bytes=-1;
        CHECK(!admissions.record(request("bad"),invalid,persist_ok,error));
        invalid=refusal();invalid.reason.assign(tracker::MAX_TEXT_BYTES+1,'x');
        CHECK(!admissions.record(request("bad"),invalid,persist_ok,error));

        // Persistence failure is visible and never replaced by another request's event.
        const auto failed=request("failed");
        CHECK(!admissions.record(failed,refusal(),[](const auto &,auto,const auto &,const auto &,
                auto &,std::string & err){err="disk full";return false;},error));
        auto failure_status=receipt(failed);
        CHECK(admissions.merge(failed,failure_status,error));
        CHECK(failure_status["ram_admission_refusal"]["events"][0]["persisted"]==false);
        CHECK(failure_status["ram_admission_refusal"]["events"][0]["persistence_error"]=="disk full");
        CHECK(!admissions.record(request("throws"),refusal(),[](const auto &,auto,const auto &,const auto &,
                auto &,auto &)->bool{throw std::runtime_error("write callback failed");},error));
        CHECK(error=="write callback failed");

        // Reentrant writes force vector growth while the outer callback still
        // uses its immutable payload copy. No registry lock may surround it.
        tracker reentrant;
        CHECK(reentrant.record(key,refusal(),[&](const auto &,auto,const json & payload,const auto &,
                auto & source,auto & err) {
            const auto before=payload.dump();
            for (unsigned i=0;i<40;++i) {
                if(!reentrant.record(request("nested-"+std::to_string(i)),refusal(),persist_ok,err))return false;
            }
            auto pending=receipt(key);
            if(reentrant.merge(key,pending,err))return false;
            reentrant.retire(key); // Must wait for this callback's acknowledgment.
            if(reentrant.request_count()!=41)return false;
            source="outer";err.clear();return before==payload.dump();
        },error));
        CHECK(reentrant.request_count()==40);

        tracker lifetimes;
        for (unsigned i=0;i<2*tracker::MAX_REQUESTS;++i) {
            const auto current=request(std::to_string(i));
            CHECK(lifetimes.record(current,refusal(),persist_ok,error));
            lifetimes.retire(current);
        }
        CHECK(lifetimes.request_count()==0);
        for (unsigned i=0;i<tracker::MAX_REQUESTS;++i)
            CHECK(lifetimes.record(request(std::to_string(i)),refusal(),persist_ok,error));
        CHECK(!lifetimes.record(request("overflow"),refusal(),persist_ok,error));
        CHECK(lifetimes.request_count()==tracker::MAX_REQUESTS);
        tracker per_request;
        for (unsigned i=0;i<tracker::MAX_REFUSALS_PER_REQUEST;++i)
            CHECK(per_request.record(key,refusal(),persist_ok,error));
        CHECK(!per_request.record(key,refusal(),persist_ok,error));

        // Durable refusal source survives reopen and remains profile/chat scoped.
        const auto parent=fs::absolute(fs::current_path());
        CHECK(parent.root_name()==L"D:");
        const auto root=parent/("compaction-admission-fixture-"+
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        CHECK(!fs::exists(root));CHECK(fs::create_directory(root));
        struct owned_fixture {
            fs::path path;
            ~owned_fixture(){std::error_code ignored;fs::remove_all(path,ignored);}
        } cleanup{root};
        std::string stored_id, dedupe;
        json original;
        const server_memory_archive::identity identity{key.profile_id,key.conversation_id,key.branch_id};
        {
            server_memory_archive::archive archive(root,8*1024*1024,0);
            const auto captured=archive.capture_messages(identity,json::array({{{"role","user"},{"content","fixture"}}}));
            CHECK(captured.error.empty());
            tracker durable;
            CHECK(durable.record(key,refusal(),[&](const auto &,auto,const json & value,const std::string & stable,
                    std::string & source,std::string & err) {
                original=value;dedupe=stable;
                const bool ok=archive.append_auxiliary_event(identity,key.branch_id,"runtime",
                    "compaction_admission_refusal_v1","refused",stable,value,source,err);
                stored_id=source;return ok;
            },error));
            durable.retire(key);
        }
        server_memory_archive::archive reopened(root,8*1024*1024,0);
        json restored;std::string source;
        CHECK(reopened.get_auxiliary_event(identity,key.branch_id,"compaction_admission_refusal_v1",
                dedupe,restored,source,error));
        CHECK(restored==original && source==stored_id);
        CHECK(reopened.append_auxiliary_event(identity,key.branch_id,"runtime",
                "compaction_admission_refusal_v1","refused",dedupe,restored,source,error));
        auto foreign_identity=identity;foreign_identity.profile_id+="foreign";
        CHECK(!reopened.get_auxiliary_event(foreign_identity,key.branch_id,"compaction_admission_refusal_v1",
                dedupe,restored,source,error));
        std::printf("compaction admission: %u model-free checks passed\n",checks);
        return 0;
    } catch (const std::exception & ex) {
        std::fprintf(stderr,"compaction admission: %s\n",ex.what());return 1;
    }
}
