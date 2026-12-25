#include "server-runtime-hub.h"
#include <cstdio>
#include <stdexcept>
#include <string>

#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (0)

int main() {
    try {
        using server_runtime_hub::RuntimeHub;
        // Runtime-owned tools with side effects must never be eligible for
        // streaming early dispatch, which runs concurrently with generation.
        for (const char * name : {"generate_image", "generate_video", "workspace_edit", "kv_checkpoint"}) {
            CHECK(!server_runtime_hub::streaming_tool_is_early_safe(name));
        }
        // Client-owned tools are never early-dispatched by the server path.
        for (const char * name : {"pty_exec", "ipc_dispatch", "fork_timeline", "uia_invoke",
                                  "core_memory_append", "repo_search"}) {
            CHECK(!server_runtime_hub::streaming_tool_is_early_safe(name));
        }
        // Read-only runtime tools follow their runtime enablement.
        for (const char * name : {"load_skill", "read_skill_resource", "list_skill_macros",
                                  "run_skill_macro", "tool_output_page"}) {
            CHECK(server_runtime_hub::streaming_tool_is_early_safe(name) ==
                  RuntimeHub::is_runtime_tool_enabled(name));
        }
        // Server read-only tools stay eligible.
        for (const char * name : {"read_file", "file_glob_search", "grep_search", "get_info"}) {
            CHECK(server_runtime_hub::streaming_tool_is_early_safe(name));
        }
        std::puts("early dispatch safety passed");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
