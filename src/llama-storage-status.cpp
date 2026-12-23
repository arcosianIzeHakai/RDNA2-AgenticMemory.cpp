#include "llama-storage-status.h"
#include <limits>
#include <type_traits>

namespace llama_storage {
namespace {
struct status_state {
    std::mutex mutex;
    std::array<stream_transfer_record,stream_status_capacity> records{};
    uint64_t sequence = 0;
    size_t next = 0;
    uint32_t count = 0;
};
static_assert(std::is_trivially_copyable<stream_transfer_record>::value,"status record must not allocate");
static_assert(sizeof(status_state)<=stream_status_baseline_bytes,"permanent status metadata must fit its shared baseline");
status_state history;
}
bool record_stream_transfer(const stream_metrics &metrics,llama_storage_direction direction,
        bool succeeded,stream_transfer_stage stage,const char *reason) noexcept {
    try {
        std::lock_guard<std::mutex> lock(history.mutex);
        if(history.sequence==std::numeric_limits<uint64_t>::max())return false;
        auto &record=history.records[history.next];
        record.metrics=metrics;record.direction=direction;record.succeeded=succeeded;record.stage=stage;
        record.sequence=++history.sequence;record.reason.fill('\0');
        if(reason){size_t i=0;for(;i+1<record.reason.size() && reason[i];++i)record.reason[i]=reason[i];}
        history.next=(history.next+1)%stream_status_capacity;
        if(history.count<stream_status_capacity)++history.count;
        return true;
    }catch(...){return false;}
}
stream_transfer_history snapshot_stream_transfers() noexcept {
    stream_transfer_history result;
    try {
        std::lock_guard<std::mutex> lock(history.mutex);
        result.latest_sequence=history.sequence;result.count=history.count;
        const size_t first=(history.next+stream_status_capacity-history.count)%stream_status_capacity;
        for(size_t i=0;i<history.count;++i)result.records[i]=history.records[(first+i)%stream_status_capacity];
        result.available=true;
    }catch(...){result={};}
    return result;
}
}
