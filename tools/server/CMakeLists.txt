include_directories(${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR} ${PROJECT_SOURCE_DIR}/src)

# server-context containing the core server logic, used by llama-server and CLI

set(TARGET server-context)

add_library(${TARGET} STATIC
    server-chat.cpp
    server-chat.h
    server-task.cpp
    server-task.h
    server-queue.cpp
    server-queue.h
    server-common.cpp
    server-common.h
    server-compat-apis.cpp
    server-compat-apis.h
    server-decision.cpp
    server-decision.h
    server-context.cpp
    server-context.h
    server-frozen-state.h
    server-document-note.cpp
    server-document-note.h
    server-native-finals.cpp
    server-native-finals.h
    server-buffered-chat-sse.cpp
    server-buffered-chat-sse.h
    server-archive-stream-format.cpp
    server-archive-stream-format.h
    server-archive-stream-state.cpp
    server-archive-stream-state.h
    server-archive-stream-flow.cpp
    server-archive-stream-flow.h
    server-archive-response.cpp
    server-archive-response.h
    server-prompt-projection.cpp
    server-prompt-projection.h
    server-rampart.cpp
    server-rampart.h
    server-prompt-compiler.cpp
    server-prompt-compiler.h
    server-loop-guard.cpp
    server-loop-guard.h
    server-identity-profile.cpp
    server-identity-profile.h
    server-dma-scheduler.cpp
    server-dma-scheduler.h
    server-placement.cpp
    server-placement.h
    server-beacon-kv.cpp
    server-beacon-kv.h
    server-agent-kv.cpp
    server-agent-kv.h
    server-episodic-anchors.cpp
    server-episodic-anchors.h
    server-reservoir.cpp
    server-reservoir.h
    server-reservoir-runtime.cpp
    server-reservoir-runtime.h
    server-realtime.cpp
    server-realtime.h
    server-stream.cpp
    server-stream.h
    server-tools.cpp
    server-tool-output-shaper.cpp
    server-tools.h
    server-mcp.cpp
    server-mcp.h
    server-mcp-native.cpp
    server-mcp-native.h
    server-schema.cpp
    server-schema.h
    server-file-clone.cpp
    server-file-clone.h
    server-memory-archive.cpp
    server-memory-archive.h
    server-tool-replay.cpp
    server-tool-replay.h
    server-replay-memo.cpp
    server-replay-memo.h
    server-idle-work.cpp
    server-idle-work.h
    server-precompaction.cpp
    server-precompaction.h
    server-partial-archive.cpp
    server-partial-archive.h
    server-completion-archive.cpp
    server-completion-archive.h
    server-compaction-admission.cpp
    server-compaction-admission.h
    server-rolling-capture.cpp
    server-rolling-capture.h
    server-working-state-v2.cpp
    server-working-state-v2.h
    server-archive-drafts.cpp
    server-archive-drafts.h
    server-disk-suffix-index.cpp
    server-disk-suffix-index.h
    server-archive-corpus-index.cpp
    server-archive-corpus-index.h
    server-archive-index-worker.h
    server-archive-index-store.cpp
    server-archive-index-store.h
    server-archive-index-provider.cpp
    server-archive-index-provider.h
    server-archive-index-request.cpp
    server-archive-index-request.h
    server-advisory-plan.cpp
    server-advisory-plan.h
    server-slot-sched.cpp
    server-slot-sched.h
    server-prompt-ram.cpp
    server-prompt-ram.h
    server-paged-kv.cpp
    server-paged-kv.h
    server-phase3-guard.cpp
    server-phase3-guard.h
    server-speculative-extensions.cpp
    server-speculative-extensions.h
    server-draft-source.cpp
    server-draft-source.h
    server-suffix-drafter.cpp
    server-suffix-drafter.h
    server-shape-autotune.cpp
    server-shape-autotune.h
    server-shadow-reference.cpp
    server-shadow-reference.h
    server-memory-intelligence.cpp
    server-memory-intelligence.h
    server-agent-safety.cpp
    server-agent-safety.h
    server-standing-orders.cpp
    server-standing-orders.h
    server-final-response-guard.cpp
    server-final-response-guard.h
    server-preemptive-scheduler.cpp
    server-preemptive-scheduler.h
    server-definition-of-done.cpp
    server-definition-of-done.h
    server-triggers.cpp
    server-triggers.h
    server-trigger-worker.cpp
    server-trigger-worker.h
    server-argus.cpp
    server-argus-inference.cpp
    server-argus-inference.h
    server-argus-workflow.cpp
    server-argus-native.cpp
    server-argus-native.h
    server-argus-native-hub.cpp
    server-argus.h
    server-activity.cpp
    server-activity.h
    server-workspace-index.cpp
    server-workspace-index.h
    server-ts-code-intel.cpp
    server-ts-code-intel.h
    server-persona-adapters.cpp
    server-persona-adapters.h
    server-computer-use-overlay.cpp
    server-computer-use-overlay.h
    server-log-service.cpp
    server-log-service.h
    server-lsp-client.cpp
    server-lsp-client.h
    server-self-trainer.cpp
    server-self-trainer.h
    server-neurosymbolic.cpp
    server-neurosymbolic.h
    server-cpu-models.cpp
    server-cpu-models.h
    server-os-ipc.cpp
    server-os-ipc.h
    server-runtime-dashboard.h
    server-runtime-hub.cpp
    server-runtime-hub.h
    server-media-gen.cpp
    server-media-gen.h
    server-media-cache.cpp
    server-media-cache.h
    server-feature-registry.cpp
    server-feature-registry.h
    server-checkpoint-registry.cpp
    server-checkpoint-registry.h
    server-uncertainty-retrieval.cpp
    server-uncertainty-retrieval.h
    server-argument-domain.cpp
    server-argument-domain.h
    server-embedding-retrieval.cpp
    server-embedding-retrieval.h
    server-weight-scrubber.cpp
    server-weight-scrubber.h
    server-streaming-tool.cpp
    server-streaming-tool.h
    server-tool-call-recovery.cpp
    server-tool-call-recovery.h
    server-approval-queue.cpp
    server-approval-queue.h
    server-duplex.cpp
    server-duplex.h
    server-hidden-probes.cpp
    server-hidden-probes.h
    server-hook-bus.cpp
    server-hook-bus.h
    server-capability-pack.cpp
    server-capability-pack.h
    server-edit-transaction.cpp
    server-edit-transaction.h
    server-workspace-timetravel.cpp
    server-workspace-timetravel.h
    server-skills-runtime.cpp
    server-skills-runtime.h
    server-skill-macro-discovery.cpp
    server-skill-macro-discovery.h
    server-output-origin-tags.cpp
    server-output-origin-worker.cpp
    server-output-origin-tags.h
    server-experience-replay.cpp
    server-experience-replay.h
    server-subagent-roles.cpp
    server-subagent-roles.h
    server-tool-evolution.cpp
    server-tool-evolution.h
    server-tool-evolution-host.h
    server-tool-artifacts.cpp
    server-tool-artifacts.h
    server-tool-plan.h
    server-tool-mediated-invocation.h
    server-skill-script-isolation.h
    server-skill-python-runtime.h
    server-tool-isolation.cpp
    server-tool-isolation.h
    server-tool-isolation-proof.h
)

if (BUILD_SHARED_LIBS)
    set_target_properties(${TARGET} PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

target_include_directories(${TARGET} PRIVATE ../mtmd)
target_include_directories(${TARGET} PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(${TARGET} PUBLIC llama-common mtmd cpp-httplib ${CMAKE_THREAD_LIBS_INIT})
target_link_libraries(${TARGET} PRIVATE vendor::hash vendor::tree-sitter llama-memory-sqlite llama-memory-miniz)
if (WIN32)
    target_link_libraries(${TARGET} PRIVATE d3d11 dxgi user32 gdi32 ole32 oleaut32 wbemuuid uiautomationcore winhttp bcrypt psapi crypt32 shell32 userenv advapi32)
endif()

# llama-server-impl: server logic, reusable by app

set(TARGET llama-server-impl)

add_library(${TARGET}
    server.cpp
    server-connect.cpp
    server-connect.h
    server-http.cpp
    server-http.h
    server-models.cpp
    server-models.h
    server-archive-service.h
    server-models-sched.cpp
    server-models-sched.h
    server-presets.cpp
    server-presets.h
)
set_target_properties(${TARGET} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)

target_include_directories(${TARGET} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(${TARGET} PRIVATE ../mtmd ${PROJECT_SOURCE_DIR})
target_link_libraries(${TARGET} PUBLIC server-context llama-ui cpp-httplib ${CMAKE_THREAD_LIBS_INIT})

add_dependencies(${TARGET} llama-ui-assets)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} LIBRARY)
endif()

# llama-server executable

set(TARGET llama-server)

add_executable(${TARGET} main.cpp)
install(TARGETS ${TARGET} RUNTIME)

target_link_libraries(${TARGET} PRIVATE llama-server-impl)
target_compile_features(${TARGET} PRIVATE cxx_std_17)

# One-shot native tool host: no server, model, ggml, HIP or GPU linkage. Static
# CRT permits staging just this executable in a private capability-free LPAC.
if (WIN32)
    add_executable(llama-tool-worker server-tool-worker.cpp server-feature-module.cpp)
    add_dependencies(llama-server llama-tool-worker)
    target_compile_features(llama-tool-worker PRIVATE cxx_std_17)
    target_link_libraries(llama-tool-worker PRIVATE vendor::nlohmann bcrypt advapi32)
    if (MSVC OR CMAKE_CXX_SIMULATE_ID STREQUAL "MSVC")
        set_property(TARGET llama-tool-worker PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    endif()
    install(TARGETS llama-tool-worker RUNTIME)
    # The native compiler receives this trusted single-header JSON resource,
    # rather than headers or include paths supplied by generated code.
    # TARGET_FILE_DIR keeps the sibling layout correct for both bin/ and
    # bin/Release/ generators. Install/package layouts use bin/ + resources/.
    set(TOOL_EVOLUTION_RESOURCE_DIR "$<TARGET_FILE_DIR:llama-tool-worker>/../resources/tool-evolution/nlohmann")
    add_custom_command(TARGET llama-tool-worker POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory "${TOOL_EVOLUTION_RESOURCE_DIR}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${PROJECT_SOURCE_DIR}/vendor/nlohmann/json.hpp" "${TOOL_EVOLUTION_RESOURCE_DIR}/json.hpp"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${PROJECT_SOURCE_DIR}/docs/rdna2/windows-release/licenses/nlohmann-json-LICENSE.txt" "${TOOL_EVOLUTION_RESOURCE_DIR}/LICENSE.txt"
        VERBATIM)
    install(FILES "${PROJECT_SOURCE_DIR}/vendor/nlohmann/json.hpp" DESTINATION resources/tool-evolution/nlohmann)
    install(FILES "${PROJECT_SOURCE_DIR}/docs/rdna2/windows-release/licenses/nlohmann-json-LICENSE.txt"
        DESTINATION resources/tool-evolution/nlohmann RENAME LICENSE.txt)
endif()
