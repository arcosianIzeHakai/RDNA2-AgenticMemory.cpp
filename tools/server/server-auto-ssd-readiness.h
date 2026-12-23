#pragma once
// Router-only loader retirement timing. No model/cache math or public ABI.
#include "server-auto-ssd.h"
#include <map>
#include <mutex>

namespace server_auto_ssd_readiness {
constexpr int64_t retire_ms=2000;
constexpr int64_t poll_ms=25;
inline bool completion_path(const std::string & path) {
    return path=="/v1/chat/completions" || path=="/chat/completions" ||
        path=="/v1/completions" || path=="/completions" || path=="/completion" ||
        path=="/v1/responses" || path=="/responses" ||
        path=="/v1/messages" || path=="/messages";
}
inline bool policy_admits(const server_auto_ssd::json & root,const std::string & name) {
    try {
        std::set<std::string> ids;
        if(root.at("prefix_mode")!=server_auto_ssd::prefix_mode || !server_auto_ssd::valid_policy_entries(root,&ids))return false;
        return ids.count(name)!=0;
    }catch(...){return false;}
}
inline bool enabled_for(const std::string & name) {
    const char * policy=std::getenv("MSTY_AUTO_SSD_CACHE_POLICY");
    if(!policy || !*policy)return false;
    try {
        const auto policy_path=server_auto_ssd::canonical(policy);
        return policy_admits(server_auto_ssd::read_json(std::filesystem::u8path(policy_path)),name);
    }catch(...){return false;}
}
struct token {int port=0;int64_t deadline=0;uint64_t generation=0;};
class registry {
    std::mutex mutex;
    std::map<std::string,token> entries;
    uint64_t generation=0;
public:
    void loaded(const std::string & name,int port,int64_t now) {
        std::lock_guard<std::mutex> lock(mutex);
        entries[name]={port,now+retire_ms,++generation};
    }
    void unloaded(const std::string & name) {
        std::lock_guard<std::mutex> lock(mutex);entries.erase(name);
    }
    token get(const std::string & name,int port) {
        std::lock_guard<std::mutex> lock(mutex);
        auto it=entries.find(name);return it!=entries.end() && it->second.port==port?it->second:token{};
    }
    token fallback(const std::string & name,int port,int64_t now) {
        std::lock_guard<std::mutex> lock(mutex);
        auto it=entries.find(name);
        if(it!=entries.end() && it->second.port==port)return it->second;
        auto value=token{port,now+retire_ms,++generation};entries[name]=value;return value;
    }
    bool current(const std::string & name,const token & expected) {
        auto actual=get(name,expected.port);return actual.generation==expected.generation && actual.generation!=0;
    }
};
enum class outcome {ready,cancelled,unavailable};
template<class Clock,class Sleep,class Cancel,class Ready>
outcome wait_until(const token & value,Clock clock,Sleep sleep,Cancel cancel,Ready ready) {
    while(true) {
        if(cancel())return outcome::cancelled;
        if(!ready())return outcome::unavailable;
        const auto now=clock();
        if(now>=value.deadline)return outcome::ready;
        sleep(std::min<int64_t>(poll_ms,value.deadline-now));
    }
}
} // namespace server_auto_ssd_readiness
