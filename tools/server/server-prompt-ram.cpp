#include "server-prompt-ram.h"

#include "llama.h"
#include "llama-ext.h"
#include "llama-kv-memory-stats.h"

#if defined(_WIN32)
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    include <windows.h>
#    include <psapi.h>
#endif

namespace server_prompt_ram {

#if defined(_WIN32)
static uint64_t process_working_set_bytes() {
    PROCESS_MEMORY_COUNTERS_EX counters = {};
    if (K32GetProcessMemoryInfo(GetCurrentProcess(),
            reinterpret_cast<PROCESS_MEMORY_COUNTERS *>(&counters), sizeof(counters))) {
        return uint64_t(counters.WorkingSetSize);
    }
    return 0;
}
#endif

sample sample_system(llama_context * ctx) {
    sample s;

#if defined(_WIN32)
    MEMORYSTATUSEX status = {};
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status)) {
        s.free_ram_bytes = uint64_t(status.ullAvailPhys);
    }
    s.process_ws_bytes = process_working_set_bytes();
#else
    (void) ctx;
#endif

    if (ctx != nullptr) {
        // KV the model may still need: the live cache footprint from the
        // memory module's own accounting stays reserved.
        const llama_kv_memory_stats kv = llama_get_kv_memory_stats(ctx);
        s.kv_projected_bytes = kv.resident_bytes();
    }

    return s;
}

} // namespace server_prompt_ram
