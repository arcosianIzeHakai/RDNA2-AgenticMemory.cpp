find_package(Threads REQUIRED)

set(archive_test_sources
    ../tools/server/server-memory-archive.cpp
    ../tools/server/server-file-clone.cpp)

if (WIN32)
    # System libraries a test executable may need directly. The shared llama
    # libraries do not propagate their private system dependencies, and some
    # tests compile server sources that call e.g. BCryptGenRandom themselves.
    link_libraries(bcrypt psapi)
endif()

# With a shared llama library the storage objects already live in llama.dll;
# linking the static testing core as well would duplicate them on the PE link
# line. The CPU-testing hooks (llama-storage-test-core) stay for static builds.
if (BUILD_SHARED_LIBS AND TARGET llama)
    set(BEE_STORAGE_TEST_CORE llama)
else()
    set(BEE_STORAGE_TEST_CORE llama-storage-test-core)
endif()

if (WIN32)
    add_library(llama-storage-test-core STATIC
        ${PROJECT_SOURCE_DIR}/src/llama-storage-integrity.cpp ${PROJECT_SOURCE_DIR}/src/llama-storage-stream.cpp ${PROJECT_SOURCE_DIR}/src/llama-storage-status.cpp ${PROJECT_SOURCE_DIR}/src/llama-storage.cpp
        ${PROJECT_SOURCE_DIR}/src/llama-storage-standalone.cpp ${PROJECT_SOURCE_DIR}/src/llama-storage-file.cpp
        ${PROJECT_SOURCE_DIR}/src/llama-storage-chain.cpp)
    target_include_directories(llama-storage-test-core PUBLIC ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/ggml/include PRIVATE ${PROJECT_SOURCE_DIR}/vendor)
    target_compile_features(llama-storage-test-core PUBLIC cxx_std_17)
    target_compile_definitions(llama-storage-test-core PRIVATE LLAMA_STORAGE_TESTING)
    target_link_libraries(llama-storage-test-core PUBLIC bcrypt psapi Threads::Threads vendor::hash llama-memory-miniz)
    add_executable(test-storage-chain rdna2/test-storage-chain.cpp)
    target_include_directories(test-storage-chain PRIVATE ${PROJECT_SOURCE_DIR}/vendor)
    target_compile_features(test-storage-chain PRIVATE cxx_std_17)
    target_link_libraries(test-storage-chain PRIVATE llama-storage-test-core)
    add_executable(storage-chain-throughput rdna2/storage-chain-throughput.cpp)
    target_compile_features(storage-chain-throughput PRIVATE cxx_std_17)
    target_link_libraries(storage-chain-throughput PRIVATE llama-storage-test-core)
    add_test(NAME test-storage-chain COMMAND test-storage-chain)
    set_tests_properties(test-storage-chain PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        LABELS "main cpu storage" TIMEOUT 120 SKIP_RETURN_CODE 77)
    add_executable(test-storage-stream rdna2/test-storage-stream.cpp)
    target_compile_definitions(test-storage-stream PRIVATE LLAMA_STORAGE_TESTING)
    add_executable(storage-throughput rdna2/storage-throughput.cpp)
    add_executable(bench-storage-first-touch rdna2/bench-storage-first-touch.cpp)
    target_include_directories(bench-storage-first-touch PRIVATE ${PROJECT_SOURCE_DIR}/vendor)
    target_compile_features(bench-storage-first-touch PRIVATE cxx_std_17)
    target_link_libraries(bench-storage-first-touch PRIVATE llama-storage-test-core)
    add_executable(bench-storage-integrity rdna2/bench-storage-integrity.cpp)
    target_compile_features(bench-storage-integrity PRIVATE cxx_std_17)
    target_link_libraries(bench-storage-integrity PRIVATE llama-storage-test-core)
    target_include_directories(storage-throughput PRIVATE ${PROJECT_SOURCE_DIR}/vendor)
    target_compile_features(storage-throughput PRIVATE cxx_std_17)
    target_link_libraries(storage-throughput PRIVATE llama-storage-test-core)
    target_include_directories(test-storage-stream PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/ggml/include)
    target_compile_features(test-storage-stream PRIVATE cxx_std_17)
    target_link_libraries(test-storage-stream PRIVATE llama-storage-test-core)
    add_executable(test-storage-integrity rdna2/test-storage-integrity.cpp)
    target_include_directories(test-storage-integrity PRIVATE ${PROJECT_SOURCE_DIR}/vendor)
    target_include_directories(test-storage-integrity PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/ggml/include)
    target_compile_features(test-storage-integrity PRIVATE cxx_std_17)
    target_link_libraries(test-storage-integrity PRIVATE llama-storage-test-core)
    add_test(NAME test-storage-integrity COMMAND test-storage-integrity)
    set_tests_properties(test-storage-integrity PROPERTIES LABELS "main cpu storage" TIMEOUT 120)
    add_executable(test-storage-standalone rdna2/test-storage-standalone.cpp)
    target_compile_features(test-storage-standalone PRIVATE cxx_std_17)
    target_link_libraries(test-storage-standalone PRIVATE llama-storage-test-core)
    add_test(NAME test-storage-standalone COMMAND test-storage-standalone)
    set_tests_properties(test-storage-standalone PROPERTIES LABELS "main cpu storage" TIMEOUT 120)
    add_executable(test-storage-file rdna2/test-storage-file.cpp)
    target_compile_features(test-storage-file PRIVATE cxx_std_17)
    target_link_libraries(test-storage-file PRIVATE llama-storage-test-core)
    add_executable(test-storage-profile rdna2/test-storage-profile.cpp)
    target_link_libraries(test-storage-profile PRIVATE llama-storage-test-core)
    target_compile_features(test-storage-profile PRIVATE cxx_std_17)
    add_executable(test-storage-calibration-policy rdna2/test-storage-calibration-policy.cpp)
    target_include_directories(test-storage-calibration-policy PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/ggml/include)
    target_compile_features(test-storage-calibration-policy PRIVATE cxx_std_17)
    add_test(NAME test-storage-calibration-policy COMMAND test-storage-calibration-policy)
    set_tests_properties(test-storage-calibration-policy PROPERTIES LABELS "main cpu storage" TIMEOUT 10)
    add_executable(test-auto-ssd-auxiliary rdna2/test-auto-ssd-auxiliary.cpp)
    target_include_directories(test-auto-ssd-auxiliary PRIVATE
        ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/vendor)
    target_compile_features(test-auto-ssd-auxiliary PRIVATE cxx_std_17)
    target_link_libraries(test-auto-ssd-auxiliary PRIVATE ${BEE_STORAGE_TEST_CORE} llama-common vendor::hash)
    # The focused Windows acceptance fixture is explicitly D:-owned on this
    # host. Other checkouts can still build the test and supply their own path.
    if (CMAKE_CURRENT_BINARY_DIR MATCHES "^[dD]:[/\\\\]")
        add_test(NAME test-storage-file COMMAND ${CMAKE_COMMAND}
            "-DTEST_BINARY=$<TARGET_FILE:test-storage-file>"
            "-DFIXTURE_PARENT=${CMAKE_CURRENT_BINARY_DIR}/storage-file-fixtures"
            -P ${CMAKE_CURRENT_SOURCE_DIR}/rdna2/run-storage-stream.cmake)
        set_tests_properties(test-storage-file PROPERTIES LABELS "main cpu storage" TIMEOUT 120)
        add_test(NAME test-storage-stream COMMAND ${CMAKE_COMMAND}
            "-DTEST_BINARY=$<TARGET_FILE:test-storage-stream>"
            "-DFIXTURE_PARENT=${CMAKE_CURRENT_BINARY_DIR}/storage-stream-fixtures"
            -P ${CMAKE_CURRENT_SOURCE_DIR}/rdna2/run-storage-stream.cmake)
        set_tests_properties(test-storage-stream PROPERTIES LABELS "main cpu storage" TIMEOUT 120)
        add_test(NAME test-storage-profile COMMAND ${CMAKE_COMMAND}
            "-DTEST_BINARY=$<TARGET_FILE:test-storage-profile>"
            "-DFIXTURE_PARENT=${CMAKE_CURRENT_BINARY_DIR}/storage-profile-fixtures"
            -P ${CMAKE_CURRENT_SOURCE_DIR}/rdna2/run-storage-profile.cmake)
        set_tests_properties(test-storage-profile PROPERTIES LABELS "main cpu storage" TIMEOUT 120)
        add_test(NAME test-auto-ssd-auxiliary COMMAND ${CMAKE_COMMAND}
            "-DTEST_BINARY=$<TARGET_FILE:test-auto-ssd-auxiliary>"
            "-DFIXTURE_PARENT=${CMAKE_CURRENT_BINARY_DIR}/auto-ssd-auxiliary-fixtures"
            -P ${CMAKE_CURRENT_SOURCE_DIR}/rdna2/run-auto-ssd-auxiliary.cmake)
        # This test asserts the unlocked RAM-admission defaults (ceiling 0 =
        # uncapped, floor 0). admit()/post_save_admit() default their
        # ceiling/floor from LLAMA_RAM_CEILING_BYTES/LLAMA_RAM_FLOOR_BYTES,
        # which workspace launchers export for real workers/servers; clear
        # them here so the unit test measures the defaults it documents.
        set_tests_properties(test-auto-ssd-auxiliary PROPERTIES LABELS "main cpu" TIMEOUT 60
            ENVIRONMENT "LLAMA_RAM_CEILING_BYTES=;LLAMA_RAM_FLOOR_BYTES=")
    endif()
endif()

llama_add_compile_flags()


find_package(Python3 COMPONENTS Interpreter QUIET)

# A command-line -DPython3_EXECUTABLE override keeps Windows backslashes in the
# cache value; embedding that path in a C string literal (LLAMA_TEST_PYTHON_EXECUTABLE
# below) would then lose the backslashes to CMake string escaping and bake e.g.
# "C:Python315python.exe" into the test. Normalize to forward slashes once.
if (Python3_EXECUTABLE)
    file(TO_CMAKE_PATH "${Python3_EXECUTABLE}" LLAMA_TEST_PYTHON_EXECUTABLE_PATH)
endif()

# Tools are added after tests at the top level; the target is resolved when
# CMake generates this test's executable path.
if (WIN32 AND LLAMA_BUILD_TOOLS AND LLAMA_BUILD_SERVER AND Python3_Interpreter_FOUND)
    add_test(NAME test-tool-worker-package
        COMMAND ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tests/test-tool-worker-package.py)
    set_tests_properties(test-tool-worker-package PROPERTIES
        ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1;RDNA2_TOOL_WORKER_BINARY=$<TARGET_FILE:llama-tool-worker>"
        LABELS "main cpu rdna2 safety" TIMEOUT 30)
endif()

if (Python3_Interpreter_FOUND)
    add_test(
        NAME test-save-load-state-result-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-save-load-state-result-static.py)
    set_property(TEST test-save-load-state-result-static PROPERTY LABELS main)

    add_test(
        NAME test-release-workflow-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-release-workflow-static.py)
    set_property(TEST test-release-workflow-static PROPERTY LABELS main)

    add_test(
        NAME test-release-ui-output
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-release-ui-output.py)
    set_property(TEST test-release-ui-output PROPERTY LABELS main)

    add_test(
        NAME test-ui-assets
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-ui-assets.py)
    set_property(TEST test-ui-assets PROPERTY LABELS main)

    add_test(
        NAME test-cache-build-deadline
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-cache-build-deadline.py)
    set_property(TEST test-cache-build-deadline PROPERTY LABELS main)

    add_test(
        NAME test-verify-windows-package
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-verify-windows-package.py)
    set_property(TEST test-verify-windows-package PROPERTY LABELS main)

    add_test(
        NAME test-backend-ops-seed-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-backend-ops-seed-static.py)
    set_property(TEST test-backend-ops-seed-static PROPERTY LABELS main)

    add_test(
        NAME test-metal-low-bit-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-metal-low-bit-static.py)
    set_property(TEST test-metal-low-bit-static PROPERTY LABELS main)

    add_test(
        NAME test-arm-cpu-feats-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-arm-cpu-feats-static.py)
    set_property(TEST test-arm-cpu-feats-static PROPERTY LABELS main)

    add_test(
        NAME test-cuda-graph-source-properties-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-cuda-graph-source-properties-static.py)
    set_property(TEST test-cuda-graph-source-properties-static PROPERTY LABELS cuda)

    add_test(
        NAME test-std-kv-tail-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-std-kv-tail-static.py)
    set_property(TEST test-std-kv-tail-static PROPERTY LABELS main)

    add_test(
        NAME test-removed-cache-types-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-removed-cache-types-static.py)
    set_property(TEST test-removed-cache-types-static PROPERTY LABELS main)

    add_test(
        NAME test-cache-type-redirects-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-cache-type-redirects-static.py)
    set_property(TEST test-cache-type-redirects-static PROPERTY LABELS main)

    add_test(
        NAME test-issue41-regressions-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-issue41-regressions-static.py)
    set_property(TEST test-issue41-regressions-static PROPERTY LABELS cuda)

    add_test(
        NAME test-cuda-mmq-low-bit-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-cuda-mmq-low-bit-static.py)
    set_property(TEST test-cuda-mmq-low-bit-static PROPERTY LABELS cuda)

    add_test(
        NAME test-hip-shuffle-compat-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-hip-shuffle-compat-static.py)
    set_property(TEST test-hip-shuffle-compat-static PROPERTY LABELS hip)

    add_test(
        NAME test-upstream-dflash-only-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-upstream-dflash-only-static.py)
    set_property(TEST test-upstream-dflash-only-static PROPERTY LABELS main)

    add_test(
        NAME test-server-loop-guard-checkpoint-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-server-loop-guard-checkpoint-static.py)
    set_property(TEST test-server-loop-guard-checkpoint-static PROPERTY LABELS main)

    add_test(
        NAME test-spec-cession-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-spec-cession-static.py)
    set_property(TEST test-spec-cession-static PROPERTY LABELS main)

    add_test(
        NAME test-upstream-merge-keepers-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-upstream-merge-keepers-static.py)
    set_property(TEST test-upstream-merge-keepers-static PROPERTY LABELS main)

    foreach(meta_static_test IN ITEMS
            meta-context-headroom
            meta-gqa-split
            meta-softmax-split
            meta-host-boundary
            dflash2-selector-placement
            windows-meta-stack)
        add_test(
            NAME test-${meta_static_test}-static
            WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
            COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-${meta_static_test}-static.py)
        set_property(TEST test-${meta_static_test}-static PROPERTY LABELS main)
    endforeach()

    add_test(
        NAME test-kvarn-eager-workspace-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-kvarn-eager-workspace-static.py)
    set_property(TEST test-kvarn-eager-workspace-static PROPERTY LABELS cuda)

    add_test(
        NAME test-kvarn-d64-parallel-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-kvarn-d64-parallel-static.py)
    set_property(TEST test-kvarn-d64-parallel-static PROPERTY LABELS cuda)

    add_test(
        NAME test-kvarn-rollback-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-kvarn-rollback-static.py)
    set_property(TEST test-kvarn-rollback-static PROPERTY LABELS main)

    add_test(
        NAME test-kvarn-mtp-sharing-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-kvarn-mtp-sharing-static.py)
    set_property(TEST test-kvarn-mtp-sharing-static PROPERTY LABELS main)

    add_test(
        NAME test-kvarn-fit-fail-closed-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-kvarn-fit-fail-closed-static.py)
    set_property(TEST test-kvarn-fit-fail-closed-static PROPERTY LABELS main)

    add_test(
        NAME test-kvarn-port-safety-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-kvarn-port-safety-static.py)
    set_property(TEST test-kvarn-port-safety-static PROPERTY LABELS cuda)

    add_test(
        NAME test-qwen4exp-qsa-kvarn-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-qwen4exp-qsa-kvarn-static.py)
    set_property(TEST test-qwen4exp-qsa-kvarn-static PROPERTY LABELS main)

    add_test(
        NAME test-kvarn-hip-tail-capability-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-kvarn-hip-tail-capability-static.py)
    set_property(TEST test-kvarn-hip-tail-capability-static PROPERTY LABELS hip)

    add_test(
        NAME test-cuda-binary-equivalence
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-cuda-binary-equivalence.py)
    set_property(TEST test-cuda-binary-equivalence PROPERTY LABELS cuda)

    add_test(
        NAME test-kvarn-hip-runtime-validation
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-kvarn-hip-runtime-validation.py ${PROJECT_SOURCE_DIR})
    set_property(TEST test-kvarn-hip-runtime-validation PROPERTY LABELS main)
endif()

# Optional args:
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build source)
    set(options)
    set(oneValueArgs)
    set(multiValueArgs LINK)
    cmake_parse_arguments(LLAMA_BUILD "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_BUILD_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_BUILD_LINK)
        set(LLAMA_BUILD_LINK llama-common)
    endif()

    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_BUILD_LINK})
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
endfunction()

function(llama_test target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    set(TEST_TARGET ${target})

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

function(llama_test_cmd target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND ${target}
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# Builds and runs a test source file.
# Optional args:
# - NAME: name of the executable & test target (defaults to the source file name without extension)
# - LABEL: label for the test (defaults to main)
# - ARGS: arguments to pass to the test executable
# - WORKING_DIRECTORY
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build_and_test source)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS LINK)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_TEST_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_TEST_LINK)
        set(LLAMA_TEST_LINK llama-common)
    endif()

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_TEST_LINK})

    add_test(
        NAME ${TEST_TARGET}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_TARGET} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

llama_build_and_test(test-io-write-host.cpp LINK ggml)

# build test-tokenizer-0 target once and add many tests
llama_build(test-tokenizer-0.cpp)

llama_test(test-tokenizer-0 NAME test-tokenizer-0-bert-bge        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-bert-bge.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-command-r       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-command-r.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-coder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-coder.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-llm    LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-llm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-falcon          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gemma-4         LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gemma-4.gguf --check-decode)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gpt-2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-bpe       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-spm       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-mpt             LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-phi-3           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-phi-3.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen35          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen35.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-refact          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-starcoder       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

if (NOT WIN32)
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-tokenizers-repo.sh
        NAME test-tokenizers-ggml-vocabs
        LABEL behavior
        WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
        ARGS https://huggingface.co/ggml-org-dev/vocabs ${PROJECT_SOURCE_DIR}/models/ggml-vocabs
    )
endif()

if (LLAMA_LLGUIDANCE)
    llama_build_and_test(test-grammar-llguidance.cpp  LABEL "main behavior"  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
endif ()

# llama_context state tests: KV and recurrent state save, load, copy, rollback
set(LLAMA_CONTEXT_TEST_SRC
    test-llama-context.cpp
    llama-context/cases-kv.cpp
    llama-context/cases-rs.cpp
    llama-context/test-case.cpp
    llama-context/test-log.cpp
    llama-context/test-runner.cpp
    llama-context/test-util.cpp
)
llama_build(${LLAMA_CONTEXT_TEST_SRC})

# Keep the legacy suites for Bee API, result, tail, and recurrent regressions.
llama_build(test-save-load-state.cpp)
llama_build(test-recurrent-state-rollback.cpp)

llama_build(test-llama-archs.cpp)
set(MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models/")
file(MAKE_DIRECTORY "${MODEL_DIR}")

if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    target_compile_definitions(test-llama-archs PRIVATE TEST_LLAMA_ARCHS_INTERNAL)
    # these tests are disabled on Windows because they use internal functions not exported with LLAMA_API (when building with shared libraries)
    llama_build_and_test(test-kv-tail-input.cpp)
    target_include_directories(test-kv-tail-input PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-nextn-flags.cpp)
    target_include_directories(test-nextn-flags PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-unicode.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-sampling.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-reasoning-budget.cpp  LABEL behavior)
    llama_build_and_test(test-grammar-parser.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-grammar-integration.cpp  LABEL behavior)
    llama_build_and_test(test-tool-name-mask.cpp LABEL "main behavior"
        ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf)
    target_include_directories(test-tool-name-mask PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-llama-grammar.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-batch-alloc.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-kv-cache.cpp LABEL behavior)
    target_include_directories(test-kv-cache PRIVATE ${PROJECT_SOURCE_DIR}/src)
    if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
        # Internal model/cache constructors are intentionally not exported by
        # the Windows DLL. Exercise them in the reusable CPU-static test tree.
        llama_build_and_test(rdna2/test-memory-restore-capability.cpp LABEL "main cpu storage" LINK llama-common ggml-cpu vendor::hash)
        target_include_directories(test-memory-restore-capability PRIVATE ${PROJECT_SOURCE_DIR}/src)
        llama_build_and_test(rdna2/test-speculative-storage-workspace.cpp LABEL "main cpu storage" LINK llama-common llama)
        target_include_directories(test-speculative-storage-workspace PRIVATE ${PROJECT_SOURCE_DIR}/src)
        llama_build_and_test(rdna2/test-speculative-archive-provider.cpp LABEL "main cpu storage" LINK llama-common llama)
        target_include_directories(test-speculative-archive-provider PRIVATE ${PROJECT_SOURCE_DIR}/src)
        if (WIN32)
        llama_build_and_test(rdna2/test-checkpoint-storage-resident.cpp LABEL "main cpu storage" LINK llama-common llama psapi)
        target_include_directories(test-checkpoint-storage-resident PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/tools/mtmd ${PROJECT_SOURCE_DIR}/common ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
        if (WIN32 AND NOT BUILD_SHARED_LIBS AND NOT LLAMA_BUILD_SERVER AND NOT LLAMA_BUILD_TOOLS)
            # The dedicated CPU component tree still needs the real token/media
            # implementations for checkpoint-planner parity, without a server.
            add_subdirectory(${PROJECT_SOURCE_DIR}/tools/mtmd ${CMAKE_CURRENT_BINARY_DIR}/checkpoint-mtmd)
        endif()
        target_sources(test-checkpoint-storage-resident PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/server-common.cpp)
        target_link_libraries(test-checkpoint-storage-resident PRIVATE mtmd vendor::hash)
        llama_build_and_test(rdna2/test-idle-ssd-edit-check.cpp LABEL "main cpu storage" LINK llama-common llama psapi bcrypt)
        target_include_directories(test-idle-ssd-edit-check PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/tools/mtmd ${PROJECT_SOURCE_DIR}/common ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
        target_sources(test-idle-ssd-edit-check PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/server-common.cpp)
        target_link_libraries(test-idle-ssd-edit-check PRIVATE mtmd vendor::hash)
        add_executable(test-storage-io-adapters rdna2/test-storage-io-adapters.cpp)
        target_include_directories(test-storage-io-adapters PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
        target_compile_features(test-storage-io-adapters PRIVATE cxx_std_17)
        target_link_libraries(test-storage-io-adapters PRIVATE llama ggml-cpu bcrypt psapi)
        add_executable(bench-storage-raw-matched rdna2/bench-storage-raw-matched.cpp)
        target_include_directories(bench-storage-raw-matched PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
        target_compile_features(bench-storage-raw-matched PRIVATE cxx_std_17)
        target_link_libraries(bench-storage-raw-matched PRIVATE llama bcrypt psapi)
        add_executable(storage-native-state-throughput rdna2/storage-native-state-throughput.cpp)
        target_include_directories(storage-native-state-throughput PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/common ${PROJECT_SOURCE_DIR}/vendor)
        target_compile_features(storage-native-state-throughput PRIVATE cxx_std_17)
        target_link_libraries(storage-native-state-throughput PRIVATE llama ggml-cpu bcrypt psapi)
        if (CMAKE_CURRENT_BINARY_DIR MATCHES "^[dD]:[/\\\\]")
            add_test(NAME test-storage-io-adapters COMMAND ${CMAKE_COMMAND}
                "-DTEST_BINARY=$<TARGET_FILE:test-storage-io-adapters>"
                "-DFIXTURE_PARENT=${CMAKE_CURRENT_BINARY_DIR}/storage-io-adapter-fixtures"
                -P ${CMAKE_CURRENT_SOURCE_DIR}/rdna2/run-storage-stream.cmake)
            set_tests_properties(test-storage-io-adapters PROPERTIES LABELS "main cpu storage" TIMEOUT 120)
        endif()
        endif()
    endif()
    if (WIN32)
        llama_build_and_test(rdna2/test-auto-ssd-stream.cpp LABEL "main cpu storage" WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR} LINK llama-common vendor::hash bcrypt psapi)
        target_include_directories(test-auto-ssd-stream PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/common ${PROJECT_SOURCE_DIR}/vendor)
    endif()
    llama_build_and_test(test-chat.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-chat PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/tools/mtmd)
    target_link_libraries(test-chat PRIVATE server-context)
    llama_build_and_test(test-server-component.cpp  LABEL behavior)
    target_include_directories(test-server-component PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/tools/mtmd)
    target_link_libraries(test-server-component PRIVATE server-context)
    llama_build_and_test(test-json-schema-to-grammar.cpp  LABEL behavior)

    if (NOT GGML_BACKEND_DL)
        llama_build(test-quantize-stats.cpp)
    endif()

    llama_build(test-gbnf-validator.cpp LINK llama)

    # build test-tokenizer-1-bpe target once and add many tests
    llama_build(test-tokenizer-1-bpe.cpp)

    # TODO: disabled due to slowness
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-aquila     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-aquila.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-falcon     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-2      LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-neox   LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-neox.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-llama-bpe  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf --ignore-merges)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-mpt        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-refact     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-starcoder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

    # build test-tokenizer-1-spm target once and add many tests
    llama_build(test-tokenizer-1-spm.cpp)

    llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-llama-spm  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
    #llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-baichuan  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-baichuan.gguf)

    # llama_build_and_test(test-double-float.cpp) # SLOW

    llama_test(test-llama-archs NAME test-lilicorr-state ARGS --test-lilicorr-state)
    llama_test(
        test-llama-archs
        NAME test-mtp-ubatch-sync
        LABEL main
        ARGS --test-mtp-ubatch-sync
    )
    llama_test(
        test-llama-archs
        NAME test-mtp-request-reset
        LABEL main
        ARGS --test-mtp-request-reset
    )
    llama_test(
        test-llama-archs
        NAME test-mtp-kvarn-routing
        LABEL main
        ARGS --test-mtp-kvarn-routing
    )
    llama_test(
        test-llama-archs
        NAME test-kvarn-state-restore
        LABEL main
        ARGS --test-kvarn-state-restore
    )
    llama_test(
        test-llama-archs
        NAME test-hybrid-iswa-kvarn
        LABEL main
        ARGS --test-hybrid-iswa-kvarn -s 12345
    )
    llama_test(
        test-llama-archs
        NAME test-qsa-exact-tail
        LABEL main
        ARGS --test-qsa-exact-tail -s 12345
    )

    # Retain the full legacy recurrent architecture sweep alongside the consolidated suite.
    llama_test(
        test-recurrent-state-rollback
        LABEL main
        ARGS --models "${MODEL_DIR}"
    )
    set_tests_properties(test-recurrent-state-rollback PROPERTIES
        FIXTURES_REQUIRED generate-models
        ENVIRONMENT "GGML_SCHED_DEBUG_REALLOC=1"
    )

    llama_test(
        test-recurrent-state-rollback
        NAME test-recurrent-state-rollback-lfm2
        LABEL main
        ARGS -m "${MODEL_DIR}/lfm2-dense.gguf"
    )
    set_tests_properties(test-recurrent-state-rollback-lfm2 PROPERTIES
        FIXTURES_REQUIRED generate-models
    )

    llama_test(
        test-recurrent-state-rollback
        NAME test-recurrent-state-rollback-nemotron-h
        LABEL main
        ARGS -m "${MODEL_DIR}/nemotron_h-dense.gguf"
    )
    set_tests_properties(test-recurrent-state-rollback-nemotron-h PROPERTIES
        FIXTURES_REQUIRED generate-models
    )
    llama_test(
        test-recurrent-state-rollback
        NAME test-recurrent-state-rollback-dsv4
        LABEL main
        ARGS -m "${MODEL_DIR}/deepseek4-moe.gguf"
    )
    set_tests_properties(test-recurrent-state-rollback-dsv4 PROPERTIES
        FIXTURES_REQUIRED generate-models
    )
    llama_test(
        test-recurrent-state-rollback
        NAME test-recurrent-state-rollback-kimi-k3
        LABEL main
        ARGS -m "${MODEL_DIR}/kimi-k3-moe.gguf"
    )
    set_tests_properties(test-recurrent-state-rollback-kimi-k3 PROPERTIES
        FIXTURES_REQUIRED generate-models
        ENVIRONMENT "GGML_SCHED_DEBUG_REALLOC=1"
    )

    # Test state save/load functionality across all architectures, using the generated dummy models
    llama_test(
        test-save-load-state
        NAME test-save-load-state-archs
        LABEL main
        ARGS --models "${MODEL_DIR}"
    )
    set_tests_properties(test-save-load-state-archs PROPERTIES FIXTURES_REQUIRED generate-models)

endif()

if (GGML_CPU AND (NOT WIN32 OR NOT BUILD_SHARED_LIBS))
    llama_build(test-fp8.cpp)
    set(FP8_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8")
    file(MAKE_DIRECTORY "${FP8_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-models LABEL "main behavior backend"
        ARGS -a llama -s 1 -o "${FP8_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-models PROPERTIES FIXTURES_SETUP fp8-models)
    llama_test(test-fp8 NAME test-fp8-requantize LABEL "main behavior backend"
        ARGS --models "${FP8_MODEL_DIR}")
    set(FP8_KV_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8-kv")
    file(MAKE_DIRECTORY "${FP8_KV_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-kv-models LABEL "main behavior backend"
        ARGS -a "^(llama|gemma3)$" -s 1 -o "${FP8_KV_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-kv-models PROPERTIES FIXTURES_SETUP fp8-kv-models)
    llama_test(test-fp8 NAME test-fp8-kv LABEL "main behavior backend"
        ARGS --models "${FP8_KV_MODEL_DIR}" --kv)
    set_tests_properties(test-fp8-requantize PROPERTIES FIXTURES_REQUIRED fp8-models)
    set_tests_properties(test-fp8-kv PROPERTIES FIXTURES_REQUIRED fp8-kv-models)
endif()

llama_test(
    test-llama-archs
    NAME test-generate-models
    LABEL "main behavior backend"
    ARGS -o "${MODEL_DIR}"
)
set_tests_properties(test-generate-models PROPERTIES
    FIXTURES_SETUP generate-models
)

# Target model for test-speculative-rejection-sampling
set(SPEC_TARGET_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-speculative-models/target")
file(MAKE_DIRECTORY "${SPEC_TARGET_DIR}")
llama_test(
    test-llama-archs
    NAME test-generate-speculative-target
    LABEL main
    ARGS -a llama -s 999 -o "${SPEC_TARGET_DIR}"
)
set_tests_properties(
    test-generate-speculative-target
    PROPERTIES FIXTURES_SETUP speculative-model
)

# To avoid recreating the model use the fixture exclude any option:
# -FA "^speculative-model$"
llama_build_and_test(test-speculative-rejection-sampling.cpp ARGS
    -m "${SPEC_TARGET_DIR}/llama-dense.gguf")
set_tests_properties(test-speculative-rejection-sampling PROPERTIES FIXTURES_REQUIRED speculative-model)

llama_build_and_test(rdna2/test-shared-kv-tree-rows.cpp LABEL "main behavior cpu speculative"
    ARGS "${SPEC_TARGET_DIR}/llama-dense.gguf" LINK llama)
set_tests_properties(test-shared-kv-tree-rows PROPERTIES FIXTURES_REQUIRED speculative-model)

# 118 - the allowed-token lm-head slice through the production graph.
llama_build_and_test(rdna2/test-lm-head-slice-graph.cpp LABEL "main cpu rdna2"
    ARGS "${SPEC_TARGET_DIR}/llama-dense.gguf" LINK llama)
set_tests_properties(test-lm-head-slice-graph PROPERTIES FIXTURES_REQUIRED speculative-model)

# 1124 ActiveKV: KV payload movement between the cache, RAM and SSD checkpoint files.
llama_build_and_test(rdna2/test-kv-tier.cpp ../tools/server/server-kv-tier.cpp ../tools/server/server-paged-kv.cpp ../tools/server/server-beacon-kv.cpp
    LABEL "main cpu rdna2 runtime" ARGS "${SPEC_TARGET_DIR}/llama-dense.gguf" LINK llama)
target_include_directories(test-kv-tier PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
set_tests_properties(test-kv-tier PROPERTIES FIXTURES_REQUIRED speculative-model)

llama_build_and_test(rdna2/test-shadow-reference.cpp ../tools/server/server-shadow-reference.cpp
    LABEL "main behavior cpu" LINK llama)
target_include_directories(test-shadow-reference PRIVATE ${PROJECT_SOURCE_DIR}/src)

llama_build_and_test(rdna2/test-draft-width-trial.cpp LABEL "main behavior cpu" LINK vendor::hash)
target_include_directories(test-draft-width-trial PRIVATE ${PROJECT_SOURCE_DIR}/vendor)

llama_build_and_test(rdna2/test-tree-suffix-proposal.cpp LABEL "main behavior cpu speculative" LINK llama)

llama_build_and_test(rdna2/test-tree-sampler-transaction.cpp LABEL "main behavior cpu speculative"
    ARGS "${SPEC_TARGET_DIR}/llama-dense.gguf" LINK llama-common llama)
set_tests_properties(test-tree-sampler-transaction PROPERTIES FIXTURES_REQUIRED speculative-model)
target_include_directories(test-tree-sampler-transaction PRIVATE ${PROJECT_SOURCE_DIR}/src)

llama_build_and_test(rdna2/test-skill-macro-discovery.cpp LABEL "main behavior cpu runtime"
    ARGS "${CMAKE_CURRENT_BINARY_DIR}/skill-macro-discovery-fixture" LINK server-context)
target_include_directories(test-skill-macro-discovery PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)

llama_build_and_test(rdna2/test-external-macro-receipts.cpp LABEL "main behavior cpu runtime"
    ARGS "${CMAKE_CURRENT_BINARY_DIR}/external-macro-receipts-fixture" LINK server-context)
target_include_directories(test-external-macro-receipts PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)

llama_build_and_test(rdna2/test-skill-macro-authoring.cpp LABEL "main behavior cpu runtime"
    ARGS "${CMAKE_CURRENT_BINARY_DIR}/skill-macro-authoring-fixture" LINK server-context)
target_include_directories(test-skill-macro-authoring PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)

llama_build_and_test(rdna2/test-skill-macro-authoring-http.cpp LABEL "main behavior cpu runtime"
    ARGS "${CMAKE_CURRENT_BINARY_DIR}/skill-macro-authoring-http-fixture" LINK server-context)
target_include_directories(test-skill-macro-authoring-http PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)

llama_build_and_test(rdna2/test-output-origin-tags.cpp LABEL "main behavior cpu runtime"
    ARGS "${CMAKE_CURRENT_BINARY_DIR}/output-origin-tags-fixtures" LINK server-context)
target_include_directories(test-output-origin-tags PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/vendor)
llama_build_and_test(rdna2/test-output-origin-worker.cpp LABEL "main behavior cpu runtime"
    ARGS "${CMAKE_CURRENT_BINARY_DIR}/output-origin-worker-fixtures" LINK server-context)
target_include_directories(test-output-origin-worker PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/vendor)
llama_build_and_test(rdna2/test-output-origin-scope.cpp LABEL "main behavior cpu runtime"
    ARGS "${CMAKE_CURRENT_BINARY_DIR}/output-origin-scope-fixtures" LINK server-context)
target_include_directories(test-output-origin-scope PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/vendor)
llama_build_and_test(rdna2/test-context-knapsack.cpp LABEL "main behavior cpu runtime"
    ARGS "${CMAKE_CURRENT_BINARY_DIR}/context-knapsack-fixtures" LINK server-context)
target_include_directories(test-context-knapsack PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/vendor)
llama_build_and_test(rdna2/test-mirror-cold-tier.cpp LABEL "main behavior cpu runtime"
    ARGS "${CMAKE_CURRENT_BINARY_DIR}/mirror-cold-tier-fixture" LINK server-context)
target_include_directories(test-mirror-cold-tier PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/vendor)
llama_build_and_test(rdna2/test-mirror-read-snapshot.cpp LABEL "main behavior cpu runtime"
    ARGS "${CMAKE_CURRENT_BINARY_DIR}/mirror-read-snapshot-fixture" LINK server-context)
target_include_directories(test-mirror-read-snapshot PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/vendor ${PROJECT_SOURCE_DIR}/vendor/sqlite)
if (WIN32)
    llama_build_and_test(rdna2/test-archive-blob-readers.cpp LABEL "main behavior cpu runtime"
        ARGS --ctest "${CMAKE_CURRENT_BINARY_DIR}/archive-blob-readers-fixtures" LINK server-context)
    target_compile_definitions(test-archive-blob-readers PRIVATE ARCHIVE_READER_PROOF=1)
    target_include_directories(test-archive-blob-readers PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/vendor ${PROJECT_SOURCE_DIR}/vendor/sqlite)
    llama_build_and_test(rdna2/test-archive-cold-retirement.cpp LABEL "main behavior cpu runtime"
        ARGS --ctest "${CMAKE_CURRENT_BINARY_DIR}/archive-cold-retirement-fixtures" LINK server-context)
    target_include_directories(test-archive-cold-retirement PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/vendor ${PROJECT_SOURCE_DIR}/vendor/sqlite)
    llama_build_and_test(rdna2/test-archive-cold-autonomous.cpp LABEL "main behavior cpu runtime"
        ARGS --ctest "${CMAKE_CURRENT_BINARY_DIR}/archive-cold-autonomous-fixtures" LINK server-context)
    target_include_directories(test-archive-cold-autonomous PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/vendor ${PROJECT_SOURCE_DIR}/vendor/sqlite)
    set_tests_properties(test-archive-blob-readers test-archive-cold-retirement test-archive-cold-autonomous PROPERTIES TIMEOUT 120)
endif()

llama_build_and_test(rdna2/test-self-quiz.cpp
    ${PROJECT_SOURCE_DIR}/tools/server/server-memory-intelligence.cpp
    LABEL "main behavior cpu runtime" ARGS "D:/Codex/work"
    LINK vendor::hash llama-memory-sqlite Threads::Threads)
target_include_directories(test-self-quiz PRIVATE ${PROJECT_SOURCE_DIR}/common ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/vendor ${PROJECT_SOURCE_DIR}/vendor/sqlite)
if(WIN32)
    target_link_libraries(test-self-quiz PRIVATE crypt32)
endif()

# Vocab-only grammar drafting checks. No inference context or GPU is created.
llama_build_and_test(rdna2/test-grammar-forced-prefix.cpp LABEL "main behavior cpu"
    ARGS "${SPEC_TARGET_DIR}/llama-dense.gguf" LINK llama-common llama)
set_tests_properties(test-grammar-forced-prefix PROPERTIES FIXTURES_REQUIRED speculative-model)

llama_build_and_test(rdna2/test-speculative-grammar.cpp LABEL "main behavior cpu storage"
    ARGS "${SPEC_TARGET_DIR}/llama-dense.gguf" LINK llama-common llama)
target_include_directories(test-speculative-grammar PRIVATE
    ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/tools/server
    ${PROJECT_SOURCE_DIR}/tools/mtmd ${PROJECT_SOURCE_DIR}/vendor)
set_tests_properties(test-speculative-grammar PROPERTIES FIXTURES_REQUIRED speculative-model)

llama_build_and_test(rdna2/test-grammar-prefix-utf8.cpp LABEL "main behavior cpu"
    ARGS "${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf" LINK llama-common llama)

# No model, inference context, network or GPU is needed for these source-local
# retrieval/draft checks. The performance option is separate from correctness.
llama_build_and_test(rdna2/test-suffix-automaton.cpp LABEL "main behavior cpu" LINK llama-common llama)
llama_build_and_test(rdna2/test-speculative-archive-suffix.cpp LABEL "main behavior cpu storage" LINK llama-common llama)
llama_build_and_test(rdna2/test-speculative-replay.cpp LABEL "main behavior cpu" LINK llama-common llama)
llama_build_and_test(rdna2/test-speculative-replay-provider.cpp LABEL "main behavior cpu storage" LINK llama-common llama)

# 1159/1164/1165 - common-area components: environment lockfile, incremental
# prompt tokenization cache and the narrow semantic response cache.
llama_build_and_test(rdna2/test-c-environment-lock.cpp LABEL "main behavior cpu" LINK llama-common)
llama_build_and_test(rdna2/test-c-semantic-cache.cpp LABEL "main behavior cpu" LINK llama-common)
llama_build_and_test(rdna2/test-c-prompt-token-cache.cpp LABEL "main behavior cpu" LINK llama-common
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})

# Test context state handling across all architectures, using the generated dummy models
llama_test(
    test-llama-context
    LABEL "main behavior backend"
    ARGS --models "${MODEL_DIR}"
)
# abort on graph reallocations that the initial reserve should have covered
set_tests_properties(test-llama-context PROPERTIES
    FIXTURES_REQUIRED generate-models
    ENVIRONMENT "GGML_SCHED_DEBUG_REALLOC=1"
)

llama_build(test-fusion.cpp)

llama_build_and_test(test-chat-peg-parser.cpp peg-parser/simple-tokenize.cpp  LABEL behavior)
llama_build_and_test(test-jinja.cpp  LABEL behavior)
llama_test(test-jinja  NAME test-jinja-py  ARGS -py  LABEL "python behavior")
llama_test_cmd(${Python3_EXECUTABLE}
    NAME test-conversion-fp8
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_conversion_fp8.py -v
)
llama_test_cmd(${Python3_EXECUTABLE}
    NAME test-kv-cache-scales
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_kv_cache_scales.py -v
)
set_property(TEST test-conversion-fp8 test-kv-cache-scales APPEND PROPERTY
    ENVIRONMENT "PYTHONPATH=${PROJECT_SOURCE_DIR}/gguf-py")
llama_build_and_test(test-json-schema.cpp  LABEL behavior)
llama_build_and_test(test-chat-auto-parser.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-chat-template.cpp  LABEL behavior)
# debug tool for chat template differential analysis (not registered as a test, run it manually)
llama_build(test-chat-analysis.cpp)
llama_build_and_test(test-log.cpp  LABEL behavior)
llama_build_and_test(
    test-peg-parser.cpp
    peg-parser/simple-tokenize.cpp
    peg-parser/test-basic.cpp
    peg-parser/test-gbnf-generation.cpp
    peg-parser/test-json-parser.cpp
    peg-parser/test-python-dict-parser.cpp
    peg-parser/test-unicode.cpp
    peg-parser/tests.h
    LABEL behavior
)

if (NOT ${CMAKE_SYSTEM_PROCESSOR} MATCHES "s390x")
    set(MODEL_NAME "stories15M-q4_0.gguf")
    set(MODEL_HASH "SHA256=66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739")
else()
    set(MODEL_NAME "stories15M-be.Q4_0.gguf")
    set(MODEL_HASH "SHA256=9aec857937849d976f30397e97eb1cabb53eb9dcb1ce4611ba8247fb5f44c65d")
endif()
set(MODEL_DEST "${CMAKE_BINARY_DIR}/${MODEL_NAME}")

add_test(NAME test-download-model COMMAND ${CMAKE_COMMAND}
    -DREPO=ggml-org-dev/stories15M
    -DDEST=${MODEL_DEST}
    -DNAME=${MODEL_NAME}
    -DHASH=${MODEL_HASH}
    -P ${PROJECT_SOURCE_DIR}/cmake/download-models.cmake
)
set_tests_properties(test-download-model PROPERTIES FIXTURES_SETUP test-download-model)

# the context state cases against a real model, the sweep above uses the generated dummy ones
llama_test(test-llama-context  NAME test-llama-context-model  LABEL "model behavior backend"  ARGS -m "${MODEL_DEST}")
set_tests_properties(test-llama-context-model PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-thread-safety.cpp  LABEL "main backend"  ARGS -m "${MODEL_DEST}" -ngl 99 -p "The meaning of life is" -n 128 -c 256 -ub 32 -np 4 -t 2)
set_tests_properties(test-thread-safety PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-arg-parser.cpp  LABEL behavior)
llama_build_and_test(test-quantize-target.cpp  LABEL "main behavior backend"  LINK llama)

llama_build_and_test(test-kv-history.cpp)
target_include_directories(test-kv-history PRIVATE ${PROJECT_SOURCE_DIR}/src)

llama_build_and_test(test-kv-cache-tail.cpp ../src/llama-kv-cache-tail.cpp)
target_include_directories(test-kv-cache-tail PRIVATE ${PROJECT_SOURCE_DIR}/src)
llama_build_and_test(test-kv-tail-request.cpp ../src/llama-kv-tail-request.cpp ../src/llama-kvarn.cpp)
target_include_directories(test-kv-tail-request PRIVATE ${PROJECT_SOURCE_DIR}/src)

llama_build_and_test(test-fit-kvarn-tail.cpp ../common/fit-kvarn-tail.cpp)
target_include_directories(test-fit-kvarn-tail PRIVATE ${PROJECT_SOURCE_DIR}/common)
add_executable(test-meta-graph-reuse test-meta-graph-reuse.cpp)
target_link_libraries(test-meta-graph-reuse PRIVATE ggml)
llama_test(test-meta-graph-reuse)
llama_test(test-meta-graph-reuse NAME test-meta-kvarn-graph-reuse ARGS kvarn)
llama_test(test-meta-graph-reuse NAME test-meta-cuda-graph-reuse LABEL cuda ARGS cuda)
llama_test(test-meta-graph-reuse NAME test-meta-kvarn-cuda-graph-reuse LABEL cuda ARGS kvarn-cuda)
llama_build_and_test(test-kv-cache-placement.cpp ../src/llama-kv-cache-placement.cpp)
target_include_directories(test-kv-cache-placement PRIVATE ${PROJECT_SOURCE_DIR}/src)
llama_build_and_test(test-std-kv-tail-graph.cpp ../src/llama-kv-cache-tail.cpp)
target_include_directories(test-std-kv-tail-graph PRIVATE ${PROJECT_SOURCE_DIR}/src)

add_executable(test-kvarn test-kvarn.cpp ../src/llama-kvarn.cpp)
target_include_directories(test-kvarn PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_compile_features(test-kvarn PRIVATE cxx_std_17)
target_link_libraries(test-kvarn PRIVATE ggml)
if (LLAMA_TESTS_INSTALL)
    install(TARGETS test-kvarn RUNTIME)
endif()
add_test(NAME test-kvarn WORKING_DIRECTORY . COMMAND $<TARGET_FILE:test-kvarn>)
set_property(TEST test-kvarn PROPERTY LABELS main)

llama_build_and_test(test-adaptive-dm.cpp)
llama_build_and_test(test-perplexity-plumbing.cpp ARGS ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-kvarn-geometry-policy.cpp)
llama_build_and_test(test-vulkan-kvarn-policy.cpp)
llama_build_and_test(test-cuda-fattn-route-policy.cpp ARGS ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-cuda-fattn-vec-policy.cpp ARGS ${PROJECT_SOURCE_DIR})
if (TARGET ggml-cuda AND NOT BUILD_SHARED_LIBS)
    target_link_libraries(test-cuda-fattn-vec-policy PRIVATE ggml-cuda)
    target_compile_definitions(test-cuda-fattn-vec-policy PRIVATE TEST_CUDA_COMPILED_PAIRS)
    if (GGML_CUDA_FA_ALL_QUANTS)
        target_compile_definitions(test-cuda-fattn-vec-policy PRIVATE TEST_CUDA_ALL_PAIRS)
    endif()
endif()
llama_build_and_test(test-cuda-zero-dim-gemm.cpp ARGS ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda/ggml-cuda.cu)
llama_build_and_test(test-cpu-out-prod.cpp)
llama_build_and_test(test-cpu-fattn-support.cpp)

# The tests subdirectory is configured before tools/server, so server-context
# is not a CMake target yet at this point.  Match test-chat above and gate on
# the build option instead; the target is resolved when the full project is
# generated.
if (WIN32 AND BUILD_SHARED_LIBS AND LLAMA_BUILD_SERVER)
    # Public llama ABI + static common/server code; no internal model/cache
    # constructors. Gate on the option because tools is configured after tests.
    llama_build_and_test(test-server-component.cpp LABEL "main cpu storage" LINK server-context)
    target_include_directories(test-server-component PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/tools/mtmd)
    llama_build_and_test(rdna2/test-auto-ssd-stream.cpp LABEL "main cpu storage" WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR} LINK llama-common vendor::hash bcrypt psapi)
    target_include_directories(test-auto-ssd-stream PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/common ${PROJECT_SOURCE_DIR}/vendor)
endif()
if (LLAMA_BUILD_SERVER)
    llama_build_and_test(test-server-loop-guard.cpp)
    target_include_directories(test-server-loop-guard PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-loop-guard PRIVATE server-context)

    llama_build_and_test(test-server-loop-guard-response.cpp)
    target_include_directories(test-server-loop-guard-response PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/tools/mtmd)
    target_link_libraries(test-server-loop-guard-response PRIVATE server-context)

    llama_build_and_test(test-server-prompt-checkpoint.cpp)
    target_include_directories(test-server-prompt-checkpoint PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/tools/mtmd)
    target_link_libraries(test-server-prompt-checkpoint PRIVATE server-context)

    # 125 - dynamic prompt-cache RAM budget (`-cram auto`): pure policy math,
    # plus a live run on the 0.5B when the model is present on this host.
    llama_build_and_test(rdna2/test-prompt-ram-budget.cpp LABEL "main cpu rdna2" LINK llama-common server-context
        ARGS --policy-only)
    target_include_directories(test-prompt-ram-budget PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/tools/mtmd ${PROJECT_SOURCE_DIR}/src)
    llama_test(test-prompt-ram-budget NAME test-prompt-ram-policy LABEL "main cpu rdna2" ARGS --policy-only)
    set_tests_properties(test-prompt-ram-policy PROPERTIES TIMEOUT 120)
    # Register unconditionally: the binary self-skips with exit 77 when the
    # host-local fixture model is absent (a configure-time EXISTS guard went
    # stale when the file was removed after configure, leaving a registered
    # test that could only fail).
    llama_test(test-prompt-ram-budget NAME test-prompt-ram-budget-live LABEL "main cpu rdna2"
        ARGS "D:/models/qwen2.5-0.5b-instruct-q4_k_m.gguf")
    set_tests_properties(test-prompt-ram-budget-live PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77)

    # input-marking-aware prompt tokenization (prompt_parts) regression tests;
    # needs a vocab-only GGUF (the qwen2 vocab provides the control special
    # tokens the tests rely on) and the GPT-OSS chat template
    llama_build_and_test(
        test-prompt-parts.cpp
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS
            ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf
            ${PROJECT_SOURCE_DIR}/models/templates/openai-gpt-oss-120b.jinja
    )
    target_include_directories(test-prompt-parts PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/tools/mtmd)
    target_link_libraries(test-prompt-parts PRIVATE server-context)

    # 1187 - RAMPART registry/priority/selection and projection persistence.
    llama_build_and_test(rdna2/test-rampart.cpp LABEL "main cpu rdna2 runtime" LINK server-context)
    target_include_directories(test-rampart PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    set_tests_properties(test-rampart PROPERTIES TIMEOUT 120)

    # 1146 - suffix draft source selection/turn boundaries and the suffix
    # drafter it wraps. CPU-only: no model, no GPU.
    llama_build_and_test(rdna2/test-draft-source.cpp LABEL "main behavior cpu speculative" LINK server-context)
    target_include_directories(test-draft-source PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    llama_build_and_test(rdna2/test-suffix-drafter.cpp LABEL "main behavior cpu speculative" LINK server-context)
    target_include_directories(test-suffix-drafter PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)

    # 1215 - self-training trainer core and adapter load/validate path.
    llama_build_and_test(rdna2/test-self-trainer.cpp LABEL "main behavior cpu runtime" LINK server-context)
    target_include_directories(test-self-trainer PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
endif()
# Upstream model-resolution coverage serves repositories through cpp-httplib.
llama_build_and_test(test-model-resolution.cpp  LABEL behavior)
# the test serves its repos from an httplib server, and the library links it privately
target_link_libraries(test-model-resolution PRIVATE cpp-httplib)

if (NOT LLAMA_SANITIZE_ADDRESS AND NOT GGML_SCHED_NO_REALLOC)
  # TODO: repair known memory leaks
  llama_build_and_test(test-opt.cpp  LABEL "main behavior backend"  LINK ggml)
endif()
llama_build_and_test(test-kv-tail-copy-transaction.cpp)
target_include_directories(test-kv-tail-copy-transaction PRIVATE ${PROJECT_SOURCE_DIR}/src)
if (GGML_METAL AND NOT GGML_BACKEND_DL)
    # calls the Metal backend's graph optimizer and fusion table directly
    llama_build_and_test(test-metal-graph-optimize.cpp  LABEL "main behavior backend"  LINK ggml ggml-metal)
    target_include_directories(test-metal-graph-optimize PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-metal)
endif()

# Bee backend coverage uses the canonical cache-type registry from common/arg.cpp.
llama_build(test-backend-ops.cpp LINK llama-common Threads::Threads)

# the internal ops of the MoE expert cache, on the devices that have them
llama_build_and_test(test-moe-cache-ops.cpp LINK ggml)

llama_build_and_test(test-backend-tensor.cpp LINK ggml)

if (GGML_CUDA)
    llama_build_and_test(test-dflash-compact-greedy.cpp LINK ggml)
    set_tests_properties(test-dflash-compact-greedy PROPERTIES SKIP_RETURN_CODE 77)
endif()
llama_build_and_test(test-sleep.cpp LINK ggml)
llama_build_and_test(test-backend-sched.cpp LINK ggml)

if (BUILD_SHARED_LIBS)
    llama_build_and_test(test-llama-mmap.cpp ${PROJECT_SOURCE_DIR}/src/llama-impl.cpp ${PROJECT_SOURCE_DIR}/src/llama-mmap.cpp LABEL behavior)
    target_compile_definitions(test-llama-mmap PRIVATE LLAMA_BUILD)
else()
    llama_build_and_test(test-llama-mmap.cpp LABEL behavior)
endif()

llama_build_and_test(test-tiled-mulmat.cpp  LABEL "main behavior backend"  LINK ggml)
llama_build_and_test(test-model-load-cancel.cpp LABEL "model behavior")
llama_build_and_test(test-autorelease.cpp       LABEL "model behavior")
llama_build_and_test(test-backend-sampler.cpp   LABEL "model behavior backend")

# Test for state restore with fragmented KV cache
# Requires a model, uses same args pattern as test-thread-safety
# TODO: run on all dummy models
llama_build_and_test(test-state-restore-fragmented.cpp LABEL "model" ARGS -m "${MODEL_DEST}")
set_tests_properties(test-state-restore-fragmented PROPERTIES FIXTURES_REQUIRED test-download-model)

# Bee regression test against the downloaded model; the upstream architecture
# matrix is registered above against the same executable.
llama_test(test-save-load-state LABEL "model" ARGS -m "${MODEL_DEST}")
set_tests_properties(test-save-load-state PROPERTIES FIXTURES_REQUIRED test-download-model)

# QuantFactory packages the Apache-2.0 SmolLM2 base model at a pinned revision.
# Its 64-element attention heads are compatible with standard q4_0 KV tails.
set(TAIL_MODEL_NAME "SmolLM2-135M.Q4_0.gguf")
set(TAIL_MODEL_DEST "${CMAKE_BINARY_DIR}/kv-tail-fixtures/${TAIL_MODEL_NAME}")
set(TAIL_MODEL_URL "https://huggingface.co/QuantFactory/SmolLM2-135M-GGUF/resolve/cccdc4886cdd3ff1c4caedb20148dcbf6b547904/SmolLM2-135M.Q4_0.gguf?download=true")
set(TAIL_MODEL_HASH "SHA256=6f96e054a48f8fcdb5814abc1203ca12c0f9cce2791ca9a5153caad8c3b5479b")
add_test(NAME test-download-tail-model COMMAND ${CMAKE_COMMAND}
    -DDEST=${TAIL_MODEL_DEST}
    -DNAME=${TAIL_MODEL_NAME}
    -DHASH=${TAIL_MODEL_HASH}
    -DURL=${TAIL_MODEL_URL}
    -P ${CMAKE_SOURCE_DIR}/cmake/download-models.cmake
)
set_tests_properties(test-download-tail-model PROPERTIES FIXTURES_SETUP test-download-tail-model)
add_test(NAME test-save-load-state-tail COMMAND test-save-load-state
    -m "${TAIL_MODEL_DEST}"
    --kv-tail-tokens 128
    --cache-type-k q4_0
    --cache-type-v q4_0
)
set_tests_properties(test-save-load-state-tail PROPERTIES
    LABELS "model"
    FIXTURES_REQUIRED test-download-tail-model
)
if (APPLE)
    llama_build(test-rset-release.cpp)
    llama_build_and_test(test-host-buffer-release.cpp LINK ggml)
endif()

if (NOT GGML_BACKEND_DL AND GGML_CPU)
    # these tests use the backends directly and cannot be built with dynamic loading
    llama_build_and_test(test-barrier.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-fns.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-perf.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-rope.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-col2im-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-conv-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-gelu-quick.cpp  LABEL "main behavior backend"  LINK ggml)
endif()

# libmtmd
llama_build_and_test(test-mtmd-c-api.c  LABEL behavior  LINK mtmd)

llama_build_and_test(test-mtmd-impl.cpp  LABEL behavior  LINK mtmd llama-common)

llama_build_and_test(test-mtmd-model.cpp  LABEL "behavior backend"  LINK mtmd)

# GGUF model data fetcher library for tests that need real model metadata
# Only compile when cpp-httplib has SSL support (CPPHTTPLIB_OPENSSL_SUPPORT)
if (TARGET cpp-httplib)
    get_target_property(_cpp_httplib_defs cpp-httplib INTERFACE_COMPILE_DEFINITIONS)
    if (_cpp_httplib_defs MATCHES "CPPHTTPLIB_OPENSSL_SUPPORT")
        add_library(gguf-model-data STATIC gguf-model-data.cpp)
        target_link_libraries(gguf-model-data PRIVATE llama-common cpp-httplib)
        target_include_directories(gguf-model-data PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

        add_executable(test-gguf-model-data test-gguf-model-data.cpp)
        target_link_libraries(test-gguf-model-data PRIVATE gguf-model-data llama-common)
        llama_test(test-gguf-model-data  LABEL "model behavior")

        # test-quant-type-selection requires gguf-model-data for remote model metadata
        llama_build_and_test(test-quant-type-selection.cpp  LABEL "model behavior"  LINK llama)
        target_link_libraries(test-quant-type-selection PRIVATE gguf-model-data)
        target_compile_definitions(test-quant-type-selection PRIVATE
            SNAPSHOT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/snapshots")
    endif()
endif()

# dummy executable - not installed
get_filename_component(TEST_TARGET test-c.c NAME_WE)
add_executable(${TEST_TARGET} test-c.c)
target_link_libraries(${TEST_TARGET} PRIVATE llama)

if (NOT LLAMA_USE_SYSTEM_GGML)
    # Check the internal quantization ABI with the C compiler, not only C++/CUDA.
    add_executable(test-prism-quants test-prism-quants.c)
    target_include_directories(test-prism-quants PRIVATE ../ggml/src)
    target_link_libraries(test-prism-quants PRIVATE ggml)
    llama_test(test-prism-quants)

    # Needs non-public ggml-impl.h
    llama_build_and_test(test-gguf.cpp  LABEL behavior  LINK ggml)

    # Needs non-public ggml{,-backend}-impl.h
    llama_build_and_test(test-alloc.cpp  LABEL "behavior backend"  LINK ggml)
endif()

llama_build(test-export-graph-ops.cpp)
if (TARGET gguf-model-data)
    target_link_libraries(test-export-graph-ops PRIVATE gguf-model-data)
    target_compile_definitions(test-export-graph-ops PRIVATE LLAMA_HF_FETCH)
endif()

add_executable(test-ggml-op-coverage test-ggml-op-coverage.cpp)
target_include_directories(test-ggml-op-coverage PRIVATE ${PROJECT_SOURCE_DIR}/ggml/include)
target_link_libraries(test-ggml-op-coverage PRIVATE ggml)
add_test(NAME test-ggml-op-coverage COMMAND $<TARGET_FILE:test-ggml-op-coverage>)
set_property(TEST test-ggml-op-coverage PROPERTY LABELS main)

if (LLAMA_BUILD_TOOLS)
    add_executable(test-perplexity-full test-perplexity-full.cpp)
    target_compile_features(test-perplexity-full PRIVATE cxx_std_17)
    target_link_libraries(test-perplexity-full PRIVATE llama-perplexity-impl)
    add_test(NAME test-perplexity-full COMMAND test-perplexity-full)
endif()

add_executable(test-qk-sinq-numeric test-qk-sinq-numeric.cpp)
target_include_directories(test-qk-sinq-numeric PRIVATE ../src)
target_compile_features(test-qk-sinq-numeric PRIVATE cxx_std_17)
target_link_libraries(test-qk-sinq-numeric PRIVATE llama-sinq-optimizer)
file(GLOB QK_SINQ_FIXTURES "${CMAKE_CURRENT_SOURCE_DIR}/sinq-reference/fixtures/*.pre.bin")
list(LENGTH QK_SINQ_FIXTURES QK_SINQ_FIXTURE_COUNT)
if (NOT QK_SINQ_FIXTURE_COUNT EQUAL 36)
    message(FATAL_ERROR "Expected all 36 locked Q_K SINQ normalization fixtures, found ${QK_SINQ_FIXTURE_COUNT}")
endif()
add_test(NAME test-qk-sinq-numeric COMMAND test-qk-sinq-numeric ${QK_SINQ_FIXTURES})

add_executable(test-sinq-activation test-sinq-activation.cpp)
target_compile_features(test-sinq-activation PRIVATE cxx_std_17)
target_link_libraries(test-sinq-activation PRIVATE llama-sinq-optimizer)
add_test(NAME test-sinq-activation COMMAND test-sinq-activation)

# Offline HF/native parity uses a tiny locally initialized Qwen3.5, never a downloaded model.
if (GGML_CPU)
    llama_build(test-sinq-activation-parity.cpp LINK llama ggml ggml-cpu)
    if (Python3_Interpreter_FOUND)
        add_test(NAME test-sinq-activation-parity COMMAND ${Python3_EXECUTABLE}
            ${PROJECT_SOURCE_DIR}/tests/test-sinq-activation-parity.py
            --runner $<TARGET_FILE:test-sinq-activation-parity>
            --output ${CMAKE_CURRENT_BINARY_DIR}/sinq-activation-parity
            --storage-smoke)
        set_tests_properties(test-sinq-activation-parity PROPERTIES
            SKIP_RETURN_CODE 77 LABELS "python behavior cpu"
            ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1;HF_HUB_OFFLINE=1;TRANSFORMERS_OFFLINE=1")
    endif()
endif()

add_executable(test-sinq-parameters test-sinq-parameters.cpp)
target_include_directories(test-sinq-parameters PRIVATE ../src ../vendor/nlohmann)
target_compile_features(test-sinq-parameters PRIVATE cxx_std_17)
target_link_libraries(test-sinq-parameters PRIVATE llama-sinq-optimizer)
add_test(NAME test-sinq-parameters COMMAND test-sinq-parameters)

add_executable(test-sinq-encoding test-sinq-encoding.cpp)
target_include_directories(test-sinq-encoding PRIVATE ../src)
target_compile_features(test-sinq-encoding PRIVATE cxx_std_17)
target_link_libraries(test-sinq-encoding PRIVATE llama-sinq-optimizer)
add_test(NAME test-sinq-encoding COMMAND test-sinq-encoding)

add_executable(test-qk-sinq-model test-qk-sinq-model.cpp)
target_compile_features(test-qk-sinq-model PRIVATE cxx_std_17)
target_include_directories(test-qk-sinq-model PRIVATE ../src ../vendor/nlohmann)
target_link_libraries(test-qk-sinq-model PRIVATE llama ggml llama-sinq-optimizer)
add_test(NAME test-qk-sinq-model COMMAND test-qk-sinq-model ${CMAKE_CURRENT_BINARY_DIR}/qk-sinq-model-fixtures)

# Uses the real model split callback, which is not exported by Windows DLLs.
if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    add_executable(test-qk-sinq-tensor-split test-qk-sinq-tensor-split.cpp)
    target_include_directories(test-qk-sinq-tensor-split PRIVATE ../src ../ggml/src)
    target_compile_features(test-qk-sinq-tensor-split PRIVATE cxx_std_17)
    target_link_libraries(test-qk-sinq-tensor-split PRIVATE llama ggml)
    add_test(NAME test-qk-sinq-tensor-split COMMAND test-qk-sinq-tensor-split)
    if (GGML_CUDA)
        add_test(NAME test-qk-sinq-tensor-split-cuda COMMAND test-qk-sinq-tensor-split cuda)
        # Compare sharding math with an unsplit F32 oracle, without the optional
        # lossy BF16 communication round-trip used by default CUDA AllReduce.
        set_tests_properties(test-qk-sinq-tensor-split-cuda PROPERTIES SKIP_RETURN_CODE 77 LABELS cuda
            ENVIRONMENT "GGML_CUDA_AR_BF16_THRESHOLD=0")
    endif()
endif()

if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    # This test directly exercises non-exported llama graph/model internals.
    # A Windows shared-lib build intentionally exports only LLAMA_API symbols;
    # compiling this internal test there cannot link by design.
    add_executable(test-qk-sinq-graph test-qk-sinq-graph.cpp)
    target_include_directories(test-qk-sinq-graph PRIVATE ../src)
    target_compile_features(test-qk-sinq-graph PRIVATE cxx_std_17)
    target_link_libraries(test-qk-sinq-graph PRIVATE llama)
    add_test(NAME test-qk-sinq-graph COMMAND test-qk-sinq-graph)
endif()
add_executable(test-qk-sinq-backend test-qk-sinq-backend.cpp)
target_include_directories(test-qk-sinq-backend PRIVATE ../src ../ggml/src)
target_compile_features(test-qk-sinq-backend PRIVATE cxx_std_17)
target_link_libraries(test-qk-sinq-backend PRIVATE llama-sinq-optimizer)
add_test(NAME test-qk-sinq-cpu COMMAND test-qk-sinq-backend CPU)
if (GGML_CUDA)
    add_test(NAME test-qk-sinq-cuda COMMAND test-qk-sinq-backend CUDA0)
    # CUDA0 is logical: inherit the caller's physical-device visibility mask.
endif()

function(add_qk_sinq_gpu_tests backend registry)
    add_test(NAME test-qk-sinq-${backend} COMMAND test-qk-sinq-backend ${registry})
    add_test(NAME test-qk-sinq-model-${backend} COMMAND test-qk-sinq-model --offload
        ${CMAKE_CURRENT_BINARY_DIR}/qk-sinq-model-${backend}-fixtures ${registry})
    set_tests_properties(test-qk-sinq-${backend} test-qk-sinq-model-${backend}
        PROPERTIES SKIP_RETURN_CODE 77 LABELS ${backend})
endfunction()
if (GGML_HIP)
    add_qk_sinq_gpu_tests(hip ROCm)
endif()
if (GGML_VULKAN)
    add_qk_sinq_gpu_tests(vulkan Vulkan)
endif()
if (GGML_METAL)
    add_qk_sinq_gpu_tests(metal MTL)
endif()

if (Python3_Interpreter_FOUND)
    add_test(NAME test-skill-shootout-receipts COMMAND ${Python3_EXECUTABLE} -B
        ${PROJECT_SOURCE_DIR}/tests/rdna2/test_skill_shootout_receipts.py)
    set_tests_properties(test-skill-shootout-receipts PROPERTIES LABELS "main python cpu runtime"
        TIMEOUT 60 ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
    add_test(NAME test-skill-rocm-dio-proof COMMAND ${Python3_EXECUTABLE} -B
        ${PROJECT_SOURCE_DIR}/tests/rdna2/test_skill_rocm_dio_proof.py)
    set_tests_properties(test-skill-rocm-dio-proof PROPERTIES LABELS "main python cpu runtime"
        TIMEOUT 60 ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
    # 1155 golden-trace/corpus gate: the four pure Python unit tests need no model.
    foreach (golden_test
            test_capture_golden_trace
            test_golden_trace_gate
            test_golden_source_identity
            test_qualify_golden_corpus)
        add_test(NAME ${golden_test} COMMAND ${Python3_EXECUTABLE} -B
            ${PROJECT_SOURCE_DIR}/tests/rdna2/${golden_test}.py)
        set_tests_properties(${golden_test} PROPERTIES LABELS "main python cpu"
            SKIP_RETURN_CODE 77
            TIMEOUT 120 ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
    endforeach()
    # The durable 24-case runner needs the B2 harness and the model files, so it
    # is a qualification test, not part of the default sweep.
    option(LLAMA_GOLDEN_CORPUS_QUALIFICATION
        "Register the 1155 golden-corpus runner (needs tmp/b2-corpus-harness.exe and the model files)" OFF)
    if (LLAMA_GOLDEN_CORPUS_QUALIFICATION)
        add_test(NAME test-golden-corpus-1155 COMMAND ${Python3_EXECUTABLE} -B
            ${PROJECT_SOURCE_DIR}/tests/rdna2/golden-corpus-1155/run_golden_corpus_1155.py)
        set_tests_properties(test-golden-corpus-1155 PROPERTIES LABELS "qualification python"
            TIMEOUT 600 ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
    endif()
    add_test(NAME test-sinq-reference-identity COMMAND ${Python3_EXECUTABLE}
        ${PROJECT_SOURCE_DIR}/tests/test-sinq-reference-identity.py)
    set_tests_properties(test-sinq-reference-identity PROPERTIES SKIP_RETURN_CODE 77
        LABELS "python behavior cpu" ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1;HF_HUB_OFFLINE=1;TRANSFORMERS_OFFLINE=1")
    if (LLAMA_BUILD_COMMON AND LLAMA_BUILD_TOOLS)
        set_tests_properties(test-qk-sinq-model PROPERTIES FIXTURES_SETUP sinq-synthetic-source)
        add_test(NAME test-sinq-direct-config-e2e COMMAND ${Python3_EXECUTABLE}
            ${PROJECT_SOURCE_DIR}/tests/test-sinq-direct-config-e2e.py
            --source ${CMAKE_CURRENT_BINARY_DIR}/qk-sinq-model-fixtures/source.gguf
            --quantize $<TARGET_FILE:llama-quantize>)
        set_tests_properties(test-sinq-direct-config-e2e PROPERTIES FIXTURES_REQUIRED sinq-synthetic-source SKIP_RETURN_CODE 77)
    endif()
    add_test(NAME test-sinq-exporter COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-sinq-exporter.py)
    set_tests_properties(test-sinq-exporter PROPERTIES WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    add_test(NAME test-qk-sinq-python-storage
        COMMAND ${Python3_EXECUTABLE} -m unittest discover -s ${PROJECT_SOURCE_DIR}/gguf-py/tests -p test_qk_sinq.py)
    set_tests_properties(test-qk-sinq-python-storage PROPERTIES WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
endif()

add_executable(test-sinq-awq-methods test-sinq-awq-methods.cpp)
target_include_directories(test-sinq-awq-methods PRIVATE ../src)
target_compile_features(test-sinq-awq-methods PRIVATE cxx_std_17)
target_link_libraries(test-sinq-awq-methods PRIVATE llama-sinq-optimizer)
add_test(NAME test-sinq-awq-methods COMMAND test-sinq-awq-methods)
add_executable(test-sinq-candidates test-sinq-candidates.cpp)
target_include_directories(test-sinq-candidates PRIVATE ../src)
target_compile_features(test-sinq-candidates PRIVATE cxx_std_17)
target_link_libraries(test-sinq-candidates PRIVATE llama-sinq-optimizer)
add_test(NAME test-sinq-candidates COMMAND test-sinq-candidates)
add_executable(test-sinq-threading test-sinq-threading.cpp)
target_include_directories(test-sinq-threading PRIVATE ../src)
target_compile_features(test-sinq-threading PRIVATE cxx_std_17)
target_include_directories(test-sinq-threading PRIVATE ../vendor/nlohmann)
target_link_libraries(test-sinq-threading PRIVATE llama-sinq-optimizer)
add_test(NAME test-sinq-threading COMMAND test-sinq-threading)
# Standalone measurement tool: performance is evidence, not a timing-based CTest gate.
add_executable(bench-sinq bench-sinq.cpp)
target_include_directories(bench-sinq PRIVATE ../src ../vendor/nlohmann ../ggml/src)
target_compile_features(bench-sinq PRIVATE cxx_std_17)
target_link_libraries(bench-sinq PRIVATE llama-sinq-optimizer)
add_executable(test-sinq-bridge-config test-sinq-bridge-config.cpp ../src/sinq/sinq-bridge-config.cpp)
target_include_directories(test-sinq-bridge-config PRIVATE ../src ../vendor/nlohmann)
target_compile_features(test-sinq-bridge-config PRIVATE cxx_std_17)
target_link_libraries(test-sinq-bridge-config PRIVATE llama-sinq-optimizer)
add_test(NAME test-sinq-bridge-config COMMAND test-sinq-bridge-config)
if (Python3_Interpreter_FOUND)
    # 146 - the metadata-validating optimizer tests run under the isolated venv
    # (tmp/venv-sinq) when it exists: its sitecustomize hides the duplicate base
    # pip distribution that makes them raise
    # "conflicting installed distribution versions for pip".
    # SINQ_PYTHON can be set in the cache; empty means auto-detect.
    set(SINQ_PYTHON "" CACHE STRING "Python interpreter for the SINQ optimizer tests (empty = tmp/venv-sinq if present, else Python3_EXECUTABLE)")
    if (NOT SINQ_PYTHON)
        if (EXISTS "${PROJECT_SOURCE_DIR}/../tmp/venv-sinq/Scripts/python.exe")
            set(SINQ_PYTHON "${PROJECT_SOURCE_DIR}/../tmp/venv-sinq/Scripts/python.exe")
        else()
            set(SINQ_PYTHON "${Python3_EXECUTABLE}")
        endif()
    endif()
    set(_sinq_venv_tests blockwise fisher optimizer-integrity score-context threading)
    foreach(optimizer_test blockwise fisher optimizer-config optimizer-contract optimizer-selection candidate-cache assembly groupwise-kl kl-execution kl-provenance stock-baseline optimizer-integrity score-context observation implementation corpora generation-resume threading backend-scoring reference-loader execution-policy final-stock-control trusted-reference prepared-assembly prepared-kl groupwise-progress summary-inventory generation-input-session)
        if (optimizer_test IN_LIST _sinq_venv_tests)
            set(_sinq_test_python "${SINQ_PYTHON}")
        else()
            set(_sinq_test_python "${Python3_EXECUTABLE}")
        endif()
        add_test(NAME test-sinq-optimizer-${optimizer_test} COMMAND ${_sinq_test_python}
            ${PROJECT_SOURCE_DIR}/tests/test-sinq-${optimizer_test}.py)
        set_tests_properties(test-sinq-optimizer-${optimizer_test} PROPERTIES
            SKIP_RETURN_CODE 77
            WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
            ENVIRONMENT "OMP_NUM_THREADS=32;MKL_NUM_THREADS=32;HF_HUB_OFFLINE=1;TRANSFORMERS_OFFLINE=1")
    endforeach()
    set_property(TEST test-sinq-optimizer-blockwise test-sinq-optimizer-fisher
        test-sinq-optimizer-optimizer-config test-sinq-optimizer-optimizer-contract
        test-sinq-optimizer-optimizer-selection test-sinq-optimizer-candidate-cache
        test-sinq-optimizer-assembly test-sinq-optimizer-groupwise-kl
        test-sinq-optimizer-kl-execution test-sinq-optimizer-kl-provenance
        test-sinq-optimizer-stock-baseline test-sinq-optimizer-optimizer-integrity
        test-sinq-optimizer-score-context test-sinq-optimizer-observation
        test-sinq-optimizer-implementation test-sinq-optimizer-corpora
        test-sinq-optimizer-generation-resume test-sinq-optimizer-threading
        test-sinq-optimizer-backend-scoring test-sinq-optimizer-reference-loader
        test-sinq-optimizer-execution-policy test-sinq-optimizer-final-stock-control
        test-sinq-optimizer-trusted-reference test-sinq-optimizer-prepared-assembly
        test-sinq-optimizer-prepared-kl test-sinq-optimizer-groupwise-progress
        test-sinq-optimizer-summary-inventory test-sinq-optimizer-generation-input-session
        APPEND PROPERTY ENVIRONMENT "PYTHONPATH=${PROJECT_SOURCE_DIR}/gguf-py")
endif()

if (Python3_Interpreter_FOUND AND LLAMA_BUILD_TOOLS AND LLAMA_BUILD_SINQ_OPTIMIZER)
    set_tests_properties(test-sinq-optimizer-assembly test-sinq-optimizer-groupwise-kl test-sinq-optimizer-stock-baseline test-sinq-optimizer-generation-resume test-sinq-optimizer-generation-input-session PROPERTIES
        ENVIRONMENT "OMP_NUM_THREADS=32;MKL_NUM_THREADS=32;HF_HUB_OFFLINE=1;TRANSFORMERS_OFFLINE=1;SINQ_NATIVE_BIN=$<TARGET_FILE_DIR:llama-quantize>")
endif()

if (LLAMA_BUILD_SERVER AND TARGET llama-memory-sqlite AND TARGET llama-memory-miniz)
    add_executable(test-working-state-v2 test-working-state-v2.cpp ../common/json.cpp
        ${archive_test_sources} ../tools/server/server-working-state-v2.cpp)
    target_include_directories(test-working-state-v2 PRIVATE ../common ../src ../tools/server ../include ../ggml/include ../vendor)
    target_compile_features(test-working-state-v2 PRIVATE cxx_std_17)
    target_link_libraries(test-working-state-v2 PRIVATE llama-common vendor::hash llama-memory-sqlite llama-memory-miniz Threads::Threads)
    add_test(NAME test-working-state-v2 COMMAND test-working-state-v2)
    set_tests_properties(test-working-state-v2 PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        LABELS "main cpu archive" TIMEOUT 180)
    add_executable(test-prefill-embedding rdna2/test-prefill-embedding.cpp ../common/json.cpp
        ${archive_test_sources})
    target_include_directories(test-prefill-embedding PRIVATE ../common ../src ../tools/server ../include ../ggml/include ../vendor)
    target_compile_features(test-prefill-embedding PRIVATE cxx_std_17)
    target_link_libraries(test-prefill-embedding PRIVATE llama-common vendor::hash llama-memory-sqlite llama-memory-miniz Threads::Threads)
    add_test(NAME test-prefill-embedding COMMAND test-prefill-embedding)
    set_tests_properties(test-prefill-embedding PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        LABELS "main cpu archive" TIMEOUT 180)
    add_executable(test-queue-idle-lifecycle rdna2/test-queue-idle-lifecycle.cpp)
    add_executable(test-media-gen-handoff rdna2/test-media-gen-handoff.cpp)
    add_executable(fake-media-worker rdna2/fake-media-worker.cpp)
    target_include_directories(fake-media-worker PRIVATE ../vendor)
    target_compile_features(fake-media-worker PRIVATE cxx_std_17)
    target_link_libraries(fake-media-worker PRIVATE Threads::Threads)
    add_executable(test-queue-media-handoff rdna2/test-queue-media-handoff.cpp)
    target_include_directories(test-queue-media-handoff PRIVATE ../tools/server ../common ../ggml/include)
    target_compile_features(test-queue-media-handoff PRIVATE cxx_std_17)
    target_link_libraries(test-queue-media-handoff PRIVATE server-context)
    add_test(NAME test-queue-media-handoff COMMAND test-queue-media-handoff)
    set_tests_properties(test-queue-media-handoff PROPERTIES LABELS "main cpu media" TIMEOUT 30)
    target_include_directories(test-media-gen-handoff PRIVATE ../tools/server ../common ../ggml/include ../vendor)
    target_compile_features(test-media-gen-handoff PRIVATE cxx_std_17)
    target_link_libraries(test-media-gen-handoff PRIVATE server-context)
    add_test(NAME test-media-gen-handoff COMMAND test-media-gen-handoff)
    set_tests_properties(test-media-gen-handoff PROPERTIES LABELS "main cpu media" TIMEOUT 60)
    add_executable(test-preset-store rdna2/test-preset-store.cpp)
    target_include_directories(test-preset-store PRIVATE ../tools/server ../common ../ggml/include ../vendor)
    target_compile_features(test-preset-store PRIVATE cxx_std_17)
    target_link_libraries(test-preset-store PRIVATE llama-server-impl)
    add_test(NAME test-preset-store COMMAND test-preset-store)
    set_tests_properties(test-preset-store PROPERTIES LABELS "main cpu presets" TIMEOUT 60)
    add_executable(test-early-dispatch-safety rdna2/test-early-dispatch-safety.cpp)
    target_include_directories(test-early-dispatch-safety PRIVATE ../tools/server ../common ../ggml/include ../vendor)
    target_compile_features(test-early-dispatch-safety PRIVATE cxx_std_17)
    target_link_libraries(test-early-dispatch-safety PRIVATE server-context)
    add_test(NAME test-early-dispatch-safety COMMAND test-early-dispatch-safety)
    set_tests_properties(test-early-dispatch-safety PROPERTIES LABELS "main cpu media" TIMEOUT 30)
    foreach(component response-reader response-tool-events document-note native-finals buffered-chat-sse
            archive-stream-format archive-stream-state archive-stream-branches archive-stream-flow archive-response archive-evidence
            prompt-projection queue-awake-lease)
        add_executable(test-${component} rdna2/test-${component}.cpp)
        target_include_directories(test-${component} PRIVATE .. ../tools/server ../common ../src ../include ../ggml/include ../vendor)
        target_compile_features(test-${component} PRIVATE cxx_std_17)
        target_link_libraries(test-${component} PRIVATE server-context vendor::hash)
        add_test(NAME test-${component} COMMAND test-${component})
        set_tests_properties(test-${component} PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
            LABELS "main cpu archive" TIMEOUT 120)
    endforeach()
    # 1206 - the branch-store fork test reads the forked metadata database.
    target_include_directories(test-archive-stream-branches PRIVATE ../vendor/sqlite)
    add_executable(test-frozen-state rdna2/test-frozen-state.cpp)
    target_include_directories(test-frozen-state PRIVATE ../tools/server ../common ../vendor)
    target_compile_features(test-frozen-state PRIVATE cxx_std_17)
    target_link_libraries(test-frozen-state PRIVATE llama-common)
    add_test(NAME test-frozen-state COMMAND test-frozen-state)
    set_tests_properties(test-frozen-state PROPERTIES LABELS "main cpu archive" TIMEOUT 30)
    add_executable(test-frozen-checkpoint-policy rdna2/test-frozen-checkpoint-policy.cpp)
    target_include_directories(test-frozen-checkpoint-policy PRIVATE ../tools/server)
    target_compile_features(test-frozen-checkpoint-policy PRIVATE cxx_std_17)
    add_test(NAME test-frozen-checkpoint-policy COMMAND test-frozen-checkpoint-policy)
    set_tests_properties(test-frozen-checkpoint-policy PROPERTIES LABELS "main cpu archive" TIMEOUT 30)
    add_executable(test-working-state-route rdna2/test-working-state-route.cpp)
    target_include_directories(test-working-state-route PRIVATE ../tools/server ../common ../src ../include ../ggml/include ../vendor)
    target_compile_features(test-working-state-route PRIVATE cxx_std_17)
    target_link_libraries(test-working-state-route PRIVATE server-context vendor::hash)
    add_test(NAME test-working-state-route COMMAND test-working-state-route)
    set_tests_properties(test-working-state-route PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        LABELS "main cpu archive" TIMEOUT 120 SKIP_RETURN_CODE 77)
    target_include_directories(test-queue-idle-lifecycle PRIVATE ../tools/server ../common ../ggml/include)
    target_compile_features(test-queue-idle-lifecycle PRIVATE cxx_std_17)
    target_link_libraries(test-queue-idle-lifecycle PRIVATE server-context)
    add_test(NAME test-queue-idle-lifecycle COMMAND test-queue-idle-lifecycle)
    set_tests_properties(test-queue-idle-lifecycle PROPERTIES LABELS "main cpu idle" TIMEOUT 30)
    add_executable(test-router-cache-flush rdna2/test-router-cache-flush.cpp)
    target_include_directories(test-router-cache-flush PRIVATE ../tools/server ../vendor)
    target_compile_features(test-router-cache-flush PRIVATE cxx_std_17)
    target_compile_options(test-router-cache-flush PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/UNDEBUG> $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-UNDEBUG>)
    add_test(NAME test-router-cache-flush COMMAND test-router-cache-flush)
    set_tests_properties(test-router-cache-flush PROPERTIES LABELS "main cpu idle" TIMEOUT 30)
    add_executable(test-rolling-capture rdna2/test-rolling-capture.cpp ../tools/server/server-rolling-capture.cpp)
    target_compile_features(test-rolling-capture PRIVATE cxx_std_17)
    target_compile_options(test-rolling-capture PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/UNDEBUG> $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-UNDEBUG>)
    add_test(NAME test-rolling-capture COMMAND test-rolling-capture)
    set_tests_properties(test-rolling-capture PROPERTIES LABELS "main cpu idle" TIMEOUT 30)
    add_executable(test-idle-work rdna2/test-idle-work.cpp ../tools/server/server-idle-work.cpp)
    target_compile_features(test-idle-work PRIVATE cxx_std_17)
    target_compile_options(test-idle-work PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/UNDEBUG> $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-UNDEBUG>)
    target_link_libraries(test-idle-work PRIVATE Threads::Threads)
    add_test(NAME test-idle-work COMMAND test-idle-work)
    set_tests_properties(test-idle-work PROPERTIES LABELS "main cpu idle" TIMEOUT 30)
    add_executable(test-media-cache rdna2/test-media-cache.cpp ../tools/server/server-media-cache.cpp)
    target_include_directories(test-media-cache PRIVATE ../tools/server ../vendor ../common ${PROJECT_SOURCE_DIR})
    target_compile_features(test-media-cache PRIVATE cxx_std_17)
    target_compile_options(test-media-cache PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/UNDEBUG> $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-UNDEBUG>)
    target_link_libraries(test-media-cache PRIVATE vendor::hash llama-memory-miniz Threads::Threads)
    add_test(NAME test-media-cache COMMAND test-media-cache)
    set_tests_properties(test-media-cache PROPERTIES LABELS "main cpu storage" TIMEOUT 120)
    add_executable(test-mcp-native-host rdna2/test-mcp-native-host.cpp)
    target_include_directories(test-mcp-native-host PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-mcp-native-host PRIVATE cxx_std_17)
    target_link_libraries(test-mcp-native-host PRIVATE server-context)
    add_test(NAME test-mcp-native-host COMMAND test-mcp-native-host $<TARGET_FILE:test-mcp-native-host>)
    set_tests_properties(test-mcp-native-host PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)
    add_executable(test-triggered-agents rdna2/test-triggered-agents.cpp ../tools/server/server-triggers.cpp)
    target_include_directories(test-triggered-agents PRIVATE ../tools/server ../vendor)
    target_compile_features(test-triggered-agents PRIVATE cxx_std_17)
    target_link_libraries(test-triggered-agents PRIVATE vendor::hash)
    add_test(NAME test-triggered-agents COMMAND test-triggered-agents "${CMAKE_CURRENT_BINARY_DIR}/trigger-test-data")
    set_tests_properties(test-triggered-agents PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)
    add_executable(test-trigger-worker rdna2/test-trigger-worker.cpp ../tools/server/server-trigger-worker.cpp)
    target_include_directories(test-trigger-worker PRIVATE ../tools/server ../vendor)
    target_compile_features(test-trigger-worker PRIVATE cxx_std_17)
    target_link_libraries(test-trigger-worker PRIVATE vendor::hash)
    add_test(NAME test-trigger-worker COMMAND test-trigger-worker)
    set_tests_properties(test-trigger-worker PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)
    add_executable(test-definition-of-done
        rdna2/test-definition-of-done.cpp
        ../tools/server/server-definition-of-done.cpp
        ../tools/server/server-argus.cpp
        ../tools/server/server-agent-safety.cpp
        ../tools/server/server-argument-domain.cpp)
    target_include_directories(test-definition-of-done PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-definition-of-done PRIVATE cxx_std_17)
    target_link_libraries(test-definition-of-done PRIVATE vendor::hash ggml-base llama-common Threads::Threads)
    if (WIN32)
        target_link_libraries(test-definition-of-done PRIVATE bcrypt)
    endif()
    add_test(NAME test-definition-of-done COMMAND test-definition-of-done "${CMAKE_CURRENT_BINARY_DIR}/dod-test-data")
    set_tests_properties(test-definition-of-done PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)
    add_executable(test-preemptive-scheduler rdna2/test-preemptive-scheduler.cpp ../tools/server/server-preemptive-scheduler.cpp)
    target_include_directories(test-preemptive-scheduler PRIVATE ../tools/server ../vendor)
    target_compile_features(test-preemptive-scheduler PRIVATE cxx_std_17)
    add_test(NAME test-preemptive-scheduler COMMAND test-preemptive-scheduler)
    set_tests_properties(test-preemptive-scheduler PROPERTIES LABELS "main cpu" TIMEOUT 60)
    add_executable(test-standing-orders rdna2/test-standing-orders.cpp ../tools/server/server-standing-orders.cpp)
    target_include_directories(test-standing-orders PRIVATE ../tools/server ../vendor)
    target_compile_features(test-standing-orders PRIVATE cxx_std_17)
    add_test(NAME test-standing-orders COMMAND test-standing-orders)
    set_tests_properties(test-standing-orders PROPERTIES LABELS "main cpu" TIMEOUT 60)
    add_executable(test-final-response-guard
        rdna2/test-final-response-guard.cpp
        ../tools/server/server-final-response-guard.cpp
        ../tools/server/server-standing-orders.cpp
        ../tools/server/server-definition-of-done.cpp)
    target_include_directories(test-final-response-guard PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-final-response-guard PRIVATE cxx_std_17)
    target_link_libraries(test-final-response-guard PRIVATE vendor::hash Threads::Threads)
    add_test(NAME test-final-response-guard COMMAND test-final-response-guard)
    set_tests_properties(test-final-response-guard PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 60)
    add_executable(test-step-guard rdna2/test-step-guard.cpp)
    target_include_directories(test-step-guard PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-step-guard PRIVATE cxx_std_17)
    target_link_libraries(test-step-guard PRIVATE server-context)
    add_test(NAME test-step-guard COMMAND test-step-guard)
    set_tests_properties(test-step-guard PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 60)
    add_executable(test-feature-registry rdna2/test-feature-registry.cpp ../tools/server/server-feature-registry.cpp)
    target_include_directories(test-feature-registry PRIVATE ../tools/server ../vendor)
    target_compile_features(test-feature-registry PRIVATE cxx_std_17)
    add_test(NAME test-feature-registry COMMAND test-feature-registry)
    set_tests_properties(test-feature-registry PROPERTIES LABELS "main cpu" TIMEOUT 60)
    add_executable(test-checkpoint-registry rdna2/test-checkpoint-registry.cpp ../tools/server/server-checkpoint-registry.cpp)
    target_include_directories(test-checkpoint-registry PRIVATE ../tools/server ../vendor)
    target_compile_features(test-checkpoint-registry PRIVATE cxx_std_17)
    target_link_libraries(test-checkpoint-registry PRIVATE vendor::hash)
    add_test(NAME test-checkpoint-registry COMMAND test-checkpoint-registry)
    set_tests_properties(test-checkpoint-registry PROPERTIES LABELS "main cpu" TIMEOUT 60)
    add_executable(test-uncertainty-retrieval rdna2/test-uncertainty-retrieval.cpp ../tools/server/server-uncertainty-retrieval.cpp)
    target_include_directories(test-uncertainty-retrieval PRIVATE ../tools/server ../vendor)
    target_compile_features(test-uncertainty-retrieval PRIVATE cxx_std_17)
    add_test(NAME test-uncertainty-retrieval COMMAND test-uncertainty-retrieval)
    set_tests_properties(test-uncertainty-retrieval PROPERTIES LABELS "main cpu" TIMEOUT 60)
    add_executable(test-argument-domain rdna2/test-argument-domain.cpp ../tools/server/server-argument-domain.cpp)
    target_include_directories(test-argument-domain PRIVATE ../tools/server ../vendor)
    target_compile_features(test-argument-domain PRIVATE cxx_std_17)
    target_link_libraries(test-argument-domain PRIVATE Threads::Threads)
    add_test(NAME test-argument-domain COMMAND test-argument-domain)
    set_tests_properties(test-argument-domain PROPERTIES LABELS "main cpu storage" TIMEOUT 120)
    # 1131 phase-aware sampler programs (tool-arguments temperature, DRY trigger).
    add_executable(test-sampler-programs rdna2/test-sampler-programs.cpp)
    target_include_directories(test-sampler-programs PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-sampler-programs PRIVATE cxx_std_17)
    target_link_libraries(test-sampler-programs PRIVATE llama-common llama)
    add_test(NAME test-sampler-programs COMMAND test-sampler-programs ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf)
    set_tests_properties(test-sampler-programs PROPERTIES LABELS "main cpu rdna2" TIMEOUT 120)
    # 1142 PoolDPP and 1143 ESamp sampler-chain consumers.
    add_executable(test-latent-samplers rdna2/test-latent-samplers.cpp)
    target_include_directories(test-latent-samplers PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-latent-samplers PRIVATE cxx_std_17)
    target_link_libraries(test-latent-samplers PRIVATE llama-common llama)
    add_test(NAME test-latent-samplers COMMAND test-latent-samplers ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf)
    set_tests_properties(test-latent-samplers PROPERTIES LABELS "main cpu rdna2" TIMEOUT 180)
    # 1132 soft thinking-budget landing ramp.
    add_executable(test-reasoning-ramp rdna2/test-reasoning-ramp.cpp)
    target_include_directories(test-reasoning-ramp PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-reasoning-ramp PRIVATE cxx_std_17)
    target_link_libraries(test-reasoning-ramp PRIVATE llama-common llama)
    add_test(NAME test-reasoning-ramp COMMAND test-reasoning-ramp)
    set_tests_properties(test-reasoning-ramp PROPERTIES LABELS "main cpu rdna2" TIMEOUT 120)
    add_executable(test-streaming-tool rdna2/test-streaming-tool.cpp ../tools/server/server-streaming-tool.cpp)
    target_include_directories(test-streaming-tool PRIVATE ../tools/server ../vendor)
    target_compile_features(test-streaming-tool PRIVATE cxx_std_17)
    target_link_libraries(test-streaming-tool PRIVATE Threads::Threads)
    add_test(NAME test-streaming-tool COMMAND test-streaming-tool)
    set_tests_properties(test-streaming-tool PROPERTIES LABELS "main cpu" TIMEOUT 120)
    # 1177 hook bus (bounded, opt-in, fail-closed command execution).
    add_executable(test-hook-bus rdna2/test-hook-bus.cpp ../tools/server/server-hook-bus.cpp)
    target_include_directories(test-hook-bus PRIVATE ../tools/server ../vendor)
    target_compile_features(test-hook-bus PRIVATE cxx_std_17)
    target_link_libraries(test-hook-bus PRIVATE Threads::Threads)
    add_test(NAME test-hook-bus COMMAND test-hook-bus)
    set_tests_properties(test-hook-bus PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 180)
    # 1170 capability packs (signed manifests, activation, rollback).
    add_executable(test-capability-pack rdna2/test-capability-pack.cpp ../tools/server/server-capability-pack.cpp)
    target_include_directories(test-capability-pack PRIVATE ../tools/server ../vendor)
    target_compile_features(test-capability-pack PRIVATE cxx_std_17)
    target_link_libraries(test-capability-pack PRIVATE vendor::hash)
    add_test(NAME test-capability-pack COMMAND test-capability-pack)
    set_tests_properties(test-capability-pack PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    # 1112 block-sparse attention read path and the env-gated dispatch.
    add_executable(test-k-block-sparse-attn rdna2/test-k-block-sparse-attn.cpp)
    target_include_directories(test-k-block-sparse-attn PRIVATE ../src ../include ../vendor)
    target_compile_features(test-k-block-sparse-attn PRIVATE cxx_std_17)
    target_link_libraries(test-k-block-sparse-attn PRIVATE llama)
    add_test(NAME test-k-block-sparse-attn COMMAND test-k-block-sparse-attn)
    set_tests_properties(test-k-block-sparse-attn PROPERTIES LABELS "main cpu rdna2" TIMEOUT 300)

    # 1183 DMA second slice: dual-pulse scheduler (directed + undirected).
    add_executable(test-dma-scheduler
        rdna2/test-dma-scheduler.cpp
        ../tools/server/server-dma-scheduler.cpp)
    target_include_directories(test-dma-scheduler PRIVATE ../tools/server ../vendor)
    target_compile_features(test-dma-scheduler PRIVATE cxx_std_17)
    add_test(NAME test-dma-scheduler COMMAND test-dma-scheduler)
    set_tests_properties(test-dma-scheduler PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    # 1183 PIA first slice: layered identity profile with provider abstraction.
    add_executable(test-identity-profile
        rdna2/test-identity-profile.cpp
        ../tools/server/server-identity-profile.cpp)
    target_include_directories(test-identity-profile PRIVATE ../tools/server ../vendor)
    target_compile_features(test-identity-profile PRIVATE cxx_std_17)
    add_test(NAME test-identity-profile COMMAND test-identity-profile)
    set_tests_properties(test-identity-profile PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    # Bounded read-only Q8_0 tensor view over the public llama API.
    add_executable(test-tensor-view rdna2/test-tensor-view.cpp)
    target_include_directories(test-tensor-view PRIVATE ../common ../src ../include ../ggml/include ../vendor)
    target_compile_features(test-tensor-view PRIVATE cxx_std_17)
    target_link_libraries(test-tensor-view PRIVATE llama)
    add_test(NAME test-tensor-view COMMAND test-tensor-view "${CMAKE_BINARY_DIR}/stories15M-q4_0.gguf")
    set_tests_properties(test-tensor-view PROPERTIES LABELS "main cpu rdna2" TIMEOUT 300 SKIP_RETURN_CODE 77)

    # 1228 registration: the bitplane speculative type is selectable by name.
    add_executable(test-speculative-registration rdna2/test-speculative-registration.cpp)
    target_include_directories(test-speculative-registration PRIVATE ../common ../src ../include ../ggml/include ../vendor)
    target_compile_features(test-speculative-registration PRIVATE cxx_std_17)
    target_link_libraries(test-speculative-registration PRIVATE llama-common llama)
    add_test(NAME test-speculative-registration COMMAND test-speculative-registration)
    set_tests_properties(test-speculative-registration PROPERTIES LABELS "main cpu rdna2" TIMEOUT 120)

    # 1121 PrismKV first slice: triplet polar codebook.
    add_executable(test-prism-kv
        rdna2/test-prism-kv.cpp
        ../src/llama-kv-prism.cpp)
    target_include_directories(test-prism-kv PRIVATE ../src ../tools/server ../vendor ../ggml/include)
    target_compile_features(test-prism-kv PRIVATE cxx_std_17)
    target_link_libraries(test-prism-kv PRIVATE ggml-base)
    add_test(NAME test-prism-kv COMMAND test-prism-kv)
    set_tests_properties(test-prism-kv PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    # 1123 graph-based KV merging first slice.
    add_executable(test-kvmerge
        rdna2/test-kvmerge.cpp
        ../src/llama-kv-merge.cpp)
    target_include_directories(test-kvmerge PRIVATE ../src ../tools/server ../vendor)
    target_compile_features(test-kvmerge PRIVATE cxx_std_17)
    add_test(NAME test-kvmerge COMMAND test-kvmerge)
    set_tests_properties(test-kvmerge PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    # 1117 PalQuant first slice: per-block format selection.
    add_executable(test-palquant-format
        rdna2/test-palquant-format.cpp
        ../tools/server/server-palquant.cpp
        ../tools/server/server-palquant-graph.cpp)
    target_include_directories(test-palquant-format PRIVATE ../tools/server ../vendor ../ggml/include)
    target_compile_features(test-palquant-format PRIVATE cxx_std_17)
    target_link_libraries(test-palquant-format PRIVATE ggml ggml-base)
    add_test(NAME test-palquant-format COMMAND test-palquant-format)
    set_tests_properties(test-palquant-format PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    # 1117 PalQuant KV palette: per-block storage layout over real cache rows.
    add_executable(test-kv-palette
        rdna2/test-kv-palette.cpp)
    target_include_directories(test-kv-palette PRIVATE ../ggml/include)
    target_compile_features(test-kv-palette PRIVATE cxx_std_17)
    target_link_libraries(test-kv-palette PRIVATE ggml-base ggml)
    add_test(NAME test-kv-palette COMMAND test-kv-palette)
    set_tests_properties(test-kv-palette PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    add_executable(test-vram-preflight-kv
        rdna2/test-vram-preflight-kv.cpp)
    target_include_directories(test-vram-preflight-kv PRIVATE ../common ../include ../ggml/include)
    target_compile_features(test-vram-preflight-kv PRIVATE cxx_std_17)
    target_link_libraries(test-vram-preflight-kv PRIVATE llama-common ggml-base ggml)
    add_test(NAME test-vram-preflight-kv COMMAND test-vram-preflight-kv)
    set_tests_properties(test-vram-preflight-kv PROPERTIES LABELS "main rdna2 runtime" TIMEOUT 60)

    # 1119 cross-layer KV sharing (xKV): the plan math lives in src/ and the
    # reference store/reader in tools/server (both entry points are exercised).
    add_executable(test-xkv
        rdna2/test-xkv.cpp
        ../src/llama-xkv.cpp
        ../tools/server/server-xkv.cpp)
    target_include_directories(test-xkv PRIVATE ../src ../tools/server ../include ../vendor ../ggml/include)
    target_compile_features(test-xkv PRIVATE cxx_std_17)
    target_link_libraries(test-xkv PRIVATE ggml-base)
    add_test(NAME test-xkv COMMAND test-xkv)
    set_tests_properties(test-xkv PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    # 1118 BeaconKV reasoning-aware eviction first slice.
    add_executable(test-beacon-kv
        rdna2/test-beacon-kv.cpp
        ../tools/server/server-beacon-kv.cpp)
    target_include_directories(test-beacon-kv PRIVATE ../src ../tools/server ../include ../vendor ../ggml/include)
    target_compile_features(test-beacon-kv PRIVATE cxx_std_17)
    # server-beacon-kv.cpp calls the llama public API (attention weights, memory, state)
    target_link_libraries(test-beacon-kv PRIVATE llama ggml-base)
    add_test(NAME test-beacon-kv COMMAND test-beacon-kv)
    set_tests_properties(test-beacon-kv PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    # 1110 agent-controlled KV: request parsing, the query summary and the
    # deletion guard of the kv_checkpoint tool (pure policy, no model).
    add_executable(test-agent-kv
        rdna2/test-agent-kv.cpp
        ../tools/server/server-agent-kv.cpp)
    target_include_directories(test-agent-kv PRIVATE ../src ../tools/server ../include ../vendor ../ggml/include)
    target_compile_features(test-agent-kv PRIVATE cxx_std_17)
    target_link_libraries(test-agent-kv PRIVATE ggml-base)
    add_test(NAME test-agent-kv COMMAND test-agent-kv)

    # 1160 - the bounded in-app log ring behind /v1/runtime?op=logs.
    add_executable(test-log-service
        rdna2/test-log-service.cpp
        ../tools/server/server-log-service.cpp)
    target_include_directories(test-log-service PRIVATE ../src ../tools/server ../include ../vendor ../ggml/include)
    target_compile_features(test-log-service PRIVATE cxx_std_17)
    add_test(NAME test-log-service COMMAND test-log-service)
    set_tests_properties(test-agent-kv PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    # 1113 tiered emergency eviction.
    add_executable(test-kv-eviction
        rdna2/test-kv-eviction.cpp
        ../src/llama-kv-eviction.cpp)
    target_include_directories(test-kv-eviction PRIVATE ../src ../tools/server ../include ../vendor ../ggml/include)
    target_compile_features(test-kv-eviction PRIVATE cxx_std_17)
    target_link_libraries(test-kv-eviction PRIVATE ggml-base)
    add_test(NAME test-kv-eviction COMMAND test-kv-eviction)
    set_tests_properties(test-kv-eviction PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    # 1113 emergency tiered eviction at the cache level: the real llama_kv_cache
    # under pressure, the opt-in LLAMA_KV_EMERGENCY_EVICT switch and the
    # fail-closed cases. Like the other cache-level tests it needs the static
    # llama archive (a shared build does not export the KV cache internals).
    if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
        llama_build_and_test(rdna2/test-kv-emergency-evict.cpp LABEL "main cpu storage" LINK llama-common ggml-cpu vendor::hash)
        target_include_directories(test-kv-emergency-evict PRIVATE ${PROJECT_SOURCE_DIR}/src)
        llama_build_and_test(rdna2/test-kv-xkv-shared.cpp LABEL "main cpu storage" LINK llama-common ggml-cpu vendor::hash)
        target_include_directories(test-kv-xkv-shared PRIVATE ${PROJECT_SOURCE_DIR}/src)
        # 1120 - the BitDecoding row codec at the KV-cache level (in-place
        # encode after a ubatch, decode before reads, fail closed otherwise).
        llama_build_and_test(rdna2/test-kv-bitdecoding.cpp LABEL "main cpu storage" LINK llama-common ggml-cpu vendor::hash)
        target_include_directories(test-kv-bitdecoding PRIVATE ${PROJECT_SOURCE_DIR}/src)
        # 1241 - the HVKV query-aware read at the KV-cache level.
        llama_build_and_test(rdna2/test-kv-hvkv.cpp LABEL "main cpu storage" LINK llama-common ggml-cpu vendor::hash)
        target_include_directories(test-kv-hvkv PRIVATE ${PROJECT_SOURCE_DIR}/src)
        # 1265 - the public per-head attention API on a tiny model; the test
        # skips (exit 0) when no model path is passed.
        llama_build_and_test(rdna2/test-attention-capture.cpp LABEL "main cpu storage" LINK llama-common ggml-cpu vendor::hash)
        target_include_directories(test-attention-capture PRIVATE ${PROJECT_SOURCE_DIR}/src)
    endif()

    # 1265 - the attention-capture test in the shared build. It uses the public
    # API plus the internal score reader for its independent softmax check, so
    # it is not one of the KV-internals tests that the block above excludes;
    # it needs nothing beyond llama-common, ggml-cpu and vendor::hash.
    if (WIN32 AND BUILD_SHARED_LIBS)
        llama_build_and_test(rdna2/test-attention-capture.cpp LABEL "main cpu storage" LINK llama-common ggml-cpu vendor::hash)
        target_include_directories(test-attention-capture PRIVATE ${PROJECT_SOURCE_DIR}/src)
    endif()

    # 1120 BitDecoding plane-major KV block.
    add_executable(test-bitdecoding
        rdna2/test-bitdecoding.cpp
        ../src/llama-kv-bitdecoding.cpp)
    target_include_directories(test-bitdecoding PRIVATE ../src ../tools/server ../include ../vendor ../ggml/include)
    target_compile_features(test-bitdecoding PRIVATE cxx_std_17)
    target_link_libraries(test-bitdecoding PRIVATE ggml-base)
    add_test(NAME test-bitdecoding COMMAND test-bitdecoding)
    set_tests_properties(test-bitdecoding PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    # 1122 H1B-KV hybrid one-bit cache (reuses the BitDecoding f16 primitives).
    add_executable(test-h1b-kv
        rdna2/test-h1b-kv.cpp
        ../src/llama-kv-h1b.cpp
        ../src/llama-kv-bitdecoding.cpp)
    target_include_directories(test-h1b-kv PRIVATE ../src ../tools/server ../include ../vendor ../ggml/include)
    target_compile_features(test-h1b-kv PRIVATE cxx_std_17)
    target_link_libraries(test-h1b-kv PRIVATE ggml-base)
    add_test(NAME test-h1b-kv COMMAND test-h1b-kv)
    set_tests_properties(test-h1b-kv PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    # 1111 paged KV across VRAM/RAM/SSD.
    add_executable(test-paged-kv
        rdna2/test-paged-kv.cpp
        ../tools/server/server-paged-kv.cpp)
    target_include_directories(test-paged-kv PRIVATE ../src ../tools/server ../include ../vendor ../ggml/include)
    target_compile_features(test-paged-kv PRIVATE cxx_std_17)
    target_link_libraries(test-paged-kv PRIVATE ggml-base)
    add_test(NAME test-paged-kv COMMAND test-paged-kv)
    set_tests_properties(test-paged-kv PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    # 1232 two-stream CPU/GPU pipelining.
    add_executable(test-pipeline
        rdna2/test-pipeline.cpp
        ../tools/server/server-pipeline.cpp)
    target_include_directories(test-pipeline PRIVATE ../src ../tools/server ../include ../vendor ../ggml/include)
    target_compile_features(test-pipeline PRIVATE cxx_std_17)
    target_link_libraries(test-pipeline PRIVATE ggml ggml-base)
    add_test(NAME test-pipeline COMMAND test-pipeline)
    set_tests_properties(test-pipeline PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    # 1232 two-stream pipelining on real HIP streams/events: predicted overlap
    # from the planner vs measured wall for a serial and a pipelined replay of
    # copy-in/compute/copy-out on a Q8 9B GGUF. Skips without GPU or model.
    add_executable(test-pipeline-overlap
        rdna2/measure-pipeline-overlap.cpp
        ../tools/server/server-pipeline.cpp)
    target_include_directories(test-pipeline-overlap PRIVATE ../src ../tools/server ../include ../vendor ../ggml/include)
    target_compile_features(test-pipeline-overlap PRIVATE cxx_std_17)
    target_link_libraries(test-pipeline-overlap PRIVATE ggml ggml-base)
    add_test(NAME test-pipeline-overlap COMMAND test-pipeline-overlap)
    set_tests_properties(test-pipeline-overlap PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 900)

    # 1233 weights on the GPU, KV elsewhere.
    add_executable(test-placement
        rdna2/test-placement.cpp
        ../tools/server/server-placement.cpp)
    target_include_directories(test-placement PRIVATE ../src ../tools/server ../include ../vendor ../ggml/include)
    target_compile_features(test-placement PRIVATE cxx_std_17)
    target_link_libraries(test-placement PRIVATE ggml ggml-base)
    add_test(NAME test-placement COMMAND test-placement)
    set_tests_properties(test-placement PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    # 1236 whole-token GPU loop (shares the 1232 event scheduler).
    add_executable(test-token-loop
        rdna2/test-token-loop.cpp
        ../tools/server/server-token-loop.cpp
        ../tools/server/server-pipeline.cpp)
    target_include_directories(test-token-loop PRIVATE ../src ../tools/server ../include ../vendor ../ggml/include)
    target_compile_features(test-token-loop PRIVATE cxx_std_17)
    target_link_libraries(test-token-loop PRIVATE ggml ggml-base)
    add_test(NAME test-token-loop COMMAND test-token-loop)
    set_tests_properties(test-token-loop PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    # 1243 single-kernel decode fusion planner.
    add_executable(test-single-kernel
        rdna2/test-single-kernel.cpp
        ../tools/server/server-single-kernel.cpp
        ../tools/server/server-pipeline.cpp)
    target_include_directories(test-single-kernel PRIVATE ../src ../tools/server ../include ../vendor ../ggml/include)
    target_compile_features(test-single-kernel PRIVATE cxx_std_17)
    target_link_libraries(test-single-kernel PRIVATE ggml ggml-base)
    add_test(NAME test-single-kernel COMMAND test-single-kernel)
    set_tests_properties(test-single-kernel PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    # 1244 Mirage persistent kernel.
    add_executable(test-persistent
        rdna2/test-persistent.cpp
        ../tools/server/server-persistent.cpp
        ../tools/server/server-pipeline.cpp)
    target_include_directories(test-persistent PRIVATE ../src ../tools/server ../include ../vendor ../ggml/include)
    target_compile_features(test-persistent PRIVATE cxx_std_17)
    target_link_libraries(test-persistent PRIVATE ggml ggml-base)
    add_test(NAME test-persistent COMMAND test-persistent)
    set_tests_properties(test-persistent PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    # 1265 retrieval heads.
    add_executable(test-retrieval-heads
        rdna2/test-retrieval-heads.cpp
        ../tools/server/server-retrieval-heads.cpp)
    target_include_directories(test-retrieval-heads PRIVATE ../src ../tools/server ../include ../vendor ../ggml/include)
    target_compile_features(test-retrieval-heads PRIVATE cxx_std_17)
    target_link_libraries(test-retrieval-heads PRIVATE ggml-base)
    add_test(NAME test-retrieval-heads COMMAND test-retrieval-heads)
    set_tests_properties(test-retrieval-heads PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    # 1241 HVKV hierarchical KV.
    add_executable(test-hvkv
        rdna2/test-hvkv.cpp
        ../src/llama-kv-hvkv.cpp)
    target_include_directories(test-hvkv PRIVATE ../src ../tools/server ../include ../vendor ../ggml/include)
    target_compile_features(test-hvkv PRIVATE cxx_std_17)
    target_link_libraries(test-hvkv PRIVATE ggml ggml-cpu)
    add_test(NAME test-hvkv COMMAND test-hvkv)
    set_tests_properties(test-hvkv PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    # 1253 - generative authoring consumer: model answer -> trajectory record
    # -> host verifier -> queue only when accepted.
    add_executable(test-skill-authoring-generative
        rdna2/test-skill-authoring-generative.cpp)
    target_include_directories(test-skill-authoring-generative PRIVATE ../src ../tools/server ../include ../vendor ../ggml/include)
    target_compile_features(test-skill-authoring-generative PRIVATE cxx_std_17)
    add_test(NAME test-skill-authoring-generative COMMAND test-skill-authoring-generative)
    set_tests_properties(test-skill-authoring-generative PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 60)

    # Registration sweep 2 (CPU-73): the remaining real unregistered tests.
    # One writable fixture directory is shared by the tests that take one.
    file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/registration-sweep-fixture)
    # The other candidates of the sweep need fixtures or arguments the tree
    # does not provide (see tmp/subagent-cpu1-report.md, CPU-73).
    foreach(registration_sweep2
            test-warm-ssd-restore
            test-policy-count)
        add_executable(${registration_sweep2} rdna2/${registration_sweep2}.cpp)
        target_include_directories(${registration_sweep2} PRIVATE ../common ../src ../tools/server ../include ../vendor ../ggml/include)
        target_compile_features(${registration_sweep2} PRIVATE cxx_std_17)
        target_link_libraries(${registration_sweep2} PRIVATE llama-common vendor::hash)
        add_test(NAME ${registration_sweep2} COMMAND ${registration_sweep2} "${CMAKE_CURRENT_BINARY_DIR}/registration-sweep-fixture")
        set_tests_properties(${registration_sweep2} PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)
    endforeach()

    if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
        llama_build_and_test(rdna2/test-k-kv-policies.cpp LABEL "main cpu storage" LINK llama-common ggml-cpu vendor::hash)
        target_include_directories(test-k-kv-policies PRIVATE ${PROJECT_SOURCE_DIR}/src)
        llama_build_and_test(rdna2/test-file-stream.cpp LABEL "main cpu storage" LINK llama-common ggml-cpu vendor::hash)
        target_include_directories(test-file-stream PRIVATE ${PROJECT_SOURCE_DIR}/src)
    endif()

    # Registration sweep (CPU-72): standalone CPU tests that existed but were
    # never registered. Pure ones link nothing; the auto-ssd ones compile the
    # storage policy source they include.
    # test-native-tool-parser needs two jinja template arguments, so it is not
    # registered here.
    foreach(registration_sweep_test
            test-skill-authoring-trajectory)
        add_executable(${registration_sweep_test} rdna2/${registration_sweep_test}.cpp)
        target_include_directories(${registration_sweep_test} PRIVATE ../common ../src ../tools/server ../include ../vendor ../ggml/include)
        target_compile_features(${registration_sweep_test} PRIVATE cxx_std_17)
        target_link_libraries(${registration_sweep_test} PRIVATE llama-common)
        add_test(NAME ${registration_sweep_test} COMMAND ${registration_sweep_test})
        set_tests_properties(${registration_sweep_test} PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)
    endforeach()

    # test-qwen2-center expects a synthetic bias-vector fixture and the
    # CPU-backend path, which it does not construct on its own; test-policy-count
    # expects a writable fixture directory. Neither is registered.
    foreach(registration_sweep_ssd
            test-rolling-common-json)
        add_executable(${registration_sweep_ssd} rdna2/${registration_sweep_ssd}.cpp)
        target_include_directories(${registration_sweep_ssd} PRIVATE ../common ../src ../tools/server ../include ../vendor ../ggml/include)
        target_compile_features(${registration_sweep_ssd} PRIVATE cxx_std_17)
        target_link_libraries(${registration_sweep_ssd} PRIVATE llama-common vendor::hash)
        add_test(NAME ${registration_sweep_ssd} COMMAND ${registration_sweep_ssd})
        set_tests_properties(${registration_sweep_ssd} PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)
    endforeach()

    # 1264 - LoRA path loading: skipped unless a model path is passed.
    add_executable(test-lora-path rdna2/test-lora-path.cpp)
    target_include_directories(test-lora-path PRIVATE ../include ../ggml/include)
    target_compile_features(test-lora-path PRIVATE cxx_std_17)
    target_link_libraries(test-lora-path PRIVATE llama-common ggml-cpu vendor::hash)
    add_test(NAME test-lora-path COMMAND test-lora-path)
    set_tests_properties(test-lora-path PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    # 1183 PIA episodic-anchor ingestion and identity-store persistence.
    add_executable(test-episodic-anchors
        rdna2/test-episodic-anchors.cpp
        ../tools/server/server-episodic-anchors.cpp
        ../tools/server/server-identity-profile.cpp
        ../tools/server/server-dma-scheduler.cpp)
    target_include_directories(test-episodic-anchors PRIVATE ../src ../tools/server ../include ../vendor ../ggml/include)
    target_compile_features(test-episodic-anchors PRIVATE cxx_std_17)
    target_link_libraries(test-episodic-anchors PRIVATE ggml-base)
    add_test(NAME test-episodic-anchors COMMAND test-episodic-anchors)
    set_tests_properties(test-episodic-anchors PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    # 1228 bit-plane Q8 self-drafting first slice.
    add_executable(test-bitplane-draft rdna2/test-bitplane-draft.cpp)
    target_include_directories(test-bitplane-draft PRIVATE ../common ../tools/server ../vendor)
    target_compile_features(test-bitplane-draft PRIVATE cxx_std_17)
    target_link_libraries(test-bitplane-draft PRIVATE llama-common)
    add_test(NAME test-bitplane-draft COMMAND test-bitplane-draft)
    set_tests_properties(test-bitplane-draft PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    # 1220 per-shape kernel autotuner: hysteretic variant choice, backend hook and GPU measurement.
    add_executable(test-shape-autotune
        rdna2/test-shape-autotune.cpp
        ../tools/server/server-shape-autotune.cpp)
    target_include_directories(test-shape-autotune PRIVATE ../tools/server ../vendor ../ggml/include)
    target_compile_features(test-shape-autotune PRIVATE cxx_std_17)
    target_link_libraries(test-shape-autotune PRIVATE ggml-base ggml)
    add_test(NAME test-shape-autotune COMMAND test-shape-autotune)
    set_tests_properties(test-shape-autotune PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 300)

    # 1231 activation sparsity: threshold-skip reference matvec and the ggml kernel.
    add_executable(test-activation-sparsity
        rdna2/test-activation-sparsity.cpp
        ../tools/server/server-sparsity.cpp)
    target_include_directories(test-activation-sparsity PRIVATE ../tools/server ../vendor ../ggml/include)
    target_compile_features(test-activation-sparsity PRIVATE cxx_std_17)
    target_link_libraries(test-activation-sparsity PRIVATE ggml-base ggml)
    add_test(NAME test-activation-sparsity COMMAND test-activation-sparsity)
    set_tests_properties(test-activation-sparsity PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    # 1214 workload-calibrated quantization first slice: sensitivity allocator.
    add_executable(test-quant-planner
        rdna2/test-quant-planner.cpp
        ../tools/server/server-quant-planner.cpp)
    target_include_directories(test-quant-planner PRIVATE ../tools/server ../vendor ../ggml/include)
    target_compile_features(test-quant-planner PRIVATE cxx_std_17)
    target_link_libraries(test-quant-planner PRIVATE ggml-base)
    add_test(NAME test-quant-planner COMMAND test-quant-planner)
    set_tests_properties(test-quant-planner PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    # 1192 TT-Distill first slice: preallocated ring with O(1) context swaps.
    add_executable(test-distill-ring
        rdna2/test-distill-ring.cpp
        ../tools/server/server-distill-ring.cpp)
    target_include_directories(test-distill-ring PRIVATE ../tools/server ../vendor)
    target_compile_features(test-distill-ring PRIVATE cxx_std_17)
    add_test(NAME test-distill-ring COMMAND test-distill-ring)
    set_tests_properties(test-distill-ring PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    # 1192 TT-Distill second slice: the ring wired to a real llama memory
    # (save/swap/restore/evict through llama_memory_seq_* on a small CPU model).
    add_executable(test-distill-memory
        rdna2/test-distill-memory.cpp
        ../tools/server/server-distill-ring.cpp
        ../tools/server/server-distill-memory.cpp)
    target_include_directories(test-distill-memory PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-distill-memory PRIVATE cxx_std_17)
    target_link_libraries(test-distill-memory PRIVATE llama-common llama ggml-base Threads::Threads)
    add_test(NAME test-distill-memory COMMAND test-distill-memory "${CMAKE_BINARY_DIR}/stories15M-q4_0.gguf")
    set_tests_properties(test-distill-memory PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 300)

    # 1264 Document-to-adapter hypernetworks first slice.
    add_executable(test-hypernet-adapter
        rdna2/test-hypernet-adapter.cpp
        ../tools/server/server-hypernet.cpp)
    target_include_directories(test-hypernet-adapter PRIVATE ../tools/server ../vendor)
    target_compile_features(test-hypernet-adapter PRIVATE cxx_std_17)
    add_test(NAME test-hypernet-adapter COMMAND test-hypernet-adapter)
    set_tests_properties(test-hypernet-adapter PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120 WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})

    # 1242 Reservoir computing first slice: fixed reservoir + ridge readout.
    add_executable(test-reservoir-readout
        rdna2/test-reservoir-readout.cpp
        ../tools/server/server-reservoir.cpp
        ../tools/server/server-reservoir-runtime.cpp)
    target_include_directories(test-reservoir-readout PRIVATE ../tools/server ../vendor ../ggml/include)
    target_link_libraries(test-reservoir-readout PRIVATE ggml-base)
    target_include_directories(test-reservoir-readout PRIVATE ../tools/server ../vendor)
    target_compile_features(test-reservoir-readout PRIVATE cxx_std_17)
    add_test(NAME test-reservoir-readout COMMAND test-reservoir-readout)
    set_tests_properties(test-reservoir-readout PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    # 1240 AXIOM first slice: hyperdimensional algebra and associative memory.
    add_executable(test-hdc-memory
        rdna2/test-hdc-memory.cpp
        ../tools/server/server-hdc.cpp)
    target_include_directories(test-hdc-memory PRIVATE ../tools/server ../vendor)
    target_compile_features(test-hdc-memory PRIVATE cxx_std_17)
    add_test(NAME test-hdc-memory COMMAND test-hdc-memory)
    set_tests_properties(test-hdc-memory PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    # 1224 feature modules over the stable C ABI: versioned descriptor symbol
    # resolved from a loaded DLL, ABI rejection, malformed metadata, legacy ABI.
    if (WIN32)
        foreach (fixture good bad-abi malformed legacy)
            add_library(feature-module-fixture-${fixture} SHARED rdna2/fixtures/feature-module-${fixture}.cpp)
            target_include_directories(feature-module-fixture-${fixture} PRIVATE ../tools/server)
            target_compile_features(feature-module-fixture-${fixture} PRIVATE cxx_std_17)
        endforeach()
        add_executable(test-feature-module
            rdna2/test-feature-module.cpp
            ../tools/server/server-feature-module.cpp)
        target_include_directories(test-feature-module PRIVATE ../tools/server ../vendor)
        target_compile_features(test-feature-module PRIVATE cxx_std_17)
        add_dependencies(test-feature-module
            feature-module-fixture-good feature-module-fixture-bad-abi
            feature-module-fixture-malformed feature-module-fixture-legacy)
        add_test(NAME test-feature-module COMMAND test-feature-module
            $<TARGET_FILE:feature-module-fixture-good>
            $<TARGET_FILE:feature-module-fixture-bad-abi>
            $<TARGET_FILE:feature-module-fixture-malformed>
            $<TARGET_FILE:feature-module-fixture-legacy>)
        set_tests_properties(test-feature-module PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 60)
    endif()

    add_executable(test-durable-edit-transaction rdna2/test-durable-edit-transaction.cpp ../tools/server/server-edit-transaction.cpp)
    target_include_directories(test-durable-edit-transaction PRIVATE ../tools/server ../vendor)
    target_compile_features(test-durable-edit-transaction PRIVATE cxx_std_17)
    target_compile_definitions(test-durable-edit-transaction PRIVATE SERVER_EDIT_TRANSACTION_TESTING)
    target_link_libraries(test-durable-edit-transaction PRIVATE vendor::hash)
    add_test(NAME test-durable-edit-transaction COMMAND test-durable-edit-transaction "${CMAKE_CURRENT_BINARY_DIR}/durable-edit-fixture")
    set_tests_properties(test-durable-edit-transaction PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    add_executable(test-edit-transaction rdna2/test-edit-transaction.cpp ../tools/server/server-edit-transaction.cpp)
    target_include_directories(test-edit-transaction PRIVATE ../tools/server ../vendor)
    target_compile_features(test-edit-transaction PRIVATE cxx_std_17)
    target_link_libraries(test-edit-transaction PRIVATE vendor::hash)
    add_test(NAME test-edit-transaction COMMAND test-edit-transaction)
    set_tests_properties(test-edit-transaction PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    add_executable(test-workspace-timetravel rdna2/test-workspace-timetravel.cpp ../tools/server/server-workspace-timetravel.cpp)
    target_include_directories(test-workspace-timetravel PRIVATE ../tools/server ../vendor)
    target_compile_features(test-workspace-timetravel PRIVATE cxx_std_17)
    target_link_libraries(test-workspace-timetravel PRIVATE vendor::hash)
    add_test(NAME test-workspace-timetravel COMMAND test-workspace-timetravel)
    set_tests_properties(test-workspace-timetravel PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    add_executable(test-skills-runtime
        rdna2/test-skills-runtime.cpp
        ../tools/server/server-skills-runtime.cpp
        ../tools/server/server-workspace-index.cpp
        ../tools/server/server-ts-code-intel.cpp)
    target_include_directories(test-skills-runtime PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-skills-runtime PRIVATE cxx_std_17)
    target_link_libraries(test-skills-runtime PRIVATE vendor::hash vendor::tree-sitter ggml-base llama-memory-sqlite llama-memory-miniz Threads::Threads)
    if (WIN32)
        target_link_libraries(test-skills-runtime PRIVATE d3d11 dxgi user32 gdi32 ole32 oleaut32 uiautomationcore winhttp bcrypt psapi)
    endif()
    add_test(NAME test-skills-runtime COMMAND test-skills-runtime "${CMAKE_CURRENT_SOURCE_DIR}/../skills")
    set_tests_properties(test-skills-runtime PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    add_executable(test-skill-model-routing
        rdna2/test-skill-model-routing.cpp
        ../tools/server/server-skills-runtime.cpp
        ../tools/server/server-workspace-index.cpp
        ../tools/server/server-ts-code-intel.cpp)
    target_include_directories(test-skill-model-routing PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-skill-model-routing PRIVATE cxx_std_17)
    target_link_libraries(test-skill-model-routing PRIVATE vendor::hash vendor::tree-sitter ggml-base llama-memory-sqlite llama-memory-miniz Threads::Threads)
    if (WIN32)
        target_link_libraries(test-skill-model-routing PRIVATE d3d11 dxgi user32 gdi32 ole32 oleaut32 uiautomationcore winhttp bcrypt psapi)
    endif()
    add_test(NAME test-skill-model-routing COMMAND test-skill-model-routing "D:/Codex/work")
    set_tests_properties(test-skill-model-routing PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    add_executable(test-skill-measurement-receipts
        rdna2/test-skill-measurement-receipts.cpp
        ../tools/server/server-skills-runtime.cpp
        ../tools/server/server-workspace-index.cpp
        ../tools/server/server-ts-code-intel.cpp)
    target_include_directories(test-skill-measurement-receipts PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-skill-measurement-receipts PRIVATE cxx_std_17)
    target_link_libraries(test-skill-measurement-receipts PRIVATE vendor::hash vendor::tree-sitter ggml-base llama-memory-sqlite llama-memory-miniz Threads::Threads)
    if (WIN32)
        target_link_libraries(test-skill-measurement-receipts PRIVATE d3d11 dxgi user32 gdi32 ole32 oleaut32 uiautomationcore winhttp bcrypt psapi)
    endif()
    add_test(NAME test-skill-measurement-receipts COMMAND test-skill-measurement-receipts "D:/Codex/work")
    set_tests_properties(test-skill-measurement-receipts PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    add_executable(test-skill-authoring-durability
        rdna2/test-skill-authoring-durability.cpp
        ../tools/server/server-skills-runtime.cpp
        ../tools/server/server-workspace-index.cpp
        ../tools/server/server-ts-code-intel.cpp)
    target_include_directories(test-skill-authoring-durability PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-skill-authoring-durability PRIVATE cxx_std_17)
    target_link_libraries(test-skill-authoring-durability PRIVATE vendor::hash vendor::tree-sitter ggml-base llama-memory-sqlite llama-memory-miniz Threads::Threads)
    if (WIN32)
        target_link_libraries(test-skill-authoring-durability PRIVATE d3d11 dxgi user32 gdi32 ole32 oleaut32 uiautomationcore winhttp bcrypt psapi)
    endif()
    add_test(NAME test-skill-authoring-durability COMMAND test-skill-authoring-durability "${CMAKE_CURRENT_BINARY_DIR}/skill-authoring-durability-fixture")
    set_tests_properties(test-skill-authoring-durability PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    add_executable(test-experience-replay
        rdna2/test-experience-replay.cpp
        ../tools/server/server-experience-replay.cpp)
    target_include_directories(test-experience-replay PRIVATE ../tools/server ../vendor)
    target_compile_features(test-experience-replay PRIVATE cxx_std_17)
    target_link_libraries(test-experience-replay PRIVATE vendor::hash Threads::Threads)
    add_test(NAME test-experience-replay COMMAND test-experience-replay "${CMAKE_CURRENT_BINARY_DIR}/experience-replay-fixture")
    set_tests_properties(test-experience-replay PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    add_executable(test-habit-prefetch
        rdna2/test-habit-prefetch.cpp
        ../tools/server/server-experience-replay.cpp)
    target_include_directories(test-habit-prefetch PRIVATE ../tools/server ../vendor)
    target_compile_features(test-habit-prefetch PRIVATE cxx_std_17)
    target_link_libraries(test-habit-prefetch PRIVATE vendor::hash Threads::Threads)
    add_test(NAME test-habit-prefetch COMMAND test-habit-prefetch "${CMAKE_CURRENT_BINARY_DIR}/habit-prefetch-fixture")
    set_tests_properties(test-habit-prefetch PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 60)

    add_executable(test-subagent-roles
        rdna2/test-subagent-roles.cpp
        ../tools/server/server-subagent-roles.cpp)
    target_include_directories(test-subagent-roles PRIVATE ../tools/server ../vendor)
    target_compile_features(test-subagent-roles PRIVATE cxx_std_17)
    target_link_libraries(test-subagent-roles PRIVATE Threads::Threads)
    add_test(NAME test-subagent-roles COMMAND test-subagent-roles)
    set_tests_properties(test-subagent-roles PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 60)

    add_executable(test-tool-evolution
        rdna2/test-tool-evolution.cpp
        ../tools/server/server-tool-evolution.cpp)
    target_include_directories(test-tool-evolution PRIVATE ../tools/server ../vendor)
    target_compile_features(test-tool-evolution PRIVATE cxx_std_17)
    target_link_libraries(test-tool-evolution PRIVATE vendor::hash Threads::Threads)
    add_test(NAME test-tool-evolution COMMAND test-tool-evolution)
    set_tests_properties(test-tool-evolution PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 60)
    add_executable(test-async-copy-plan rdna2/test-async-copy-plan.cpp)
    target_include_directories(test-async-copy-plan PRIVATE ../ggml/include)
    target_compile_features(test-async-copy-plan PRIVATE cxx_std_17)
    target_link_libraries(test-async-copy-plan PRIVATE ggml-base)
    add_test(NAME test-async-copy-plan COMMAND test-async-copy-plan)
    set_tests_properties(test-async-copy-plan PROPERTIES LABELS "main cpu" TIMEOUT 30)
    add_executable(test-tool-call-recovery rdna2/test-tool-call-recovery.cpp ../tools/server/server-tool-call-recovery.cpp)
    target_include_directories(test-tool-call-recovery PRIVATE ../tools/server ../common ../src ../include ../ggml/include ../vendor)
    target_compile_features(test-tool-call-recovery PRIVATE cxx_std_17)
    target_link_libraries(test-tool-call-recovery PRIVATE llama-common Threads::Threads)
    add_test(NAME test-tool-call-recovery COMMAND test-tool-call-recovery)
    set_tests_properties(test-tool-call-recovery PROPERTIES LABELS "main cpu" TIMEOUT 120)
    foreach(component precompaction archive-drafts advisory-plan partial-archive completion-archive compaction-admission)
        add_executable(test-${component} rdna2/test-${component}.cpp ../common/json.cpp
            ${archive_test_sources} ../tools/server/server-${component}.cpp)
        target_include_directories(test-${component} PRIVATE ../common ../src ../tools/server ../include ../ggml/include ../vendor)
        target_compile_features(test-${component} PRIVATE cxx_std_17)
        target_link_libraries(test-${component} PRIVATE llama-common vendor::hash llama-memory-sqlite llama-memory-miniz)
        add_test(NAME test-${component} COMMAND test-${component})
        set_tests_properties(test-${component} PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
            LABELS "main cpu archive" TIMEOUT 120 SKIP_RETURN_CODE 77)
    endforeach()
    target_include_directories(test-partial-archive PRIVATE ${PROJECT_SOURCE_DIR})
    target_sources(test-precompaction PRIVATE ../tools/server/server-idle-work.cpp)
    foreach(diagnostic flight-recorder prefix-diagnostics)
        add_executable(test-${diagnostic} rdna2/test-${diagnostic}.cpp ../common/json.cpp)
        target_include_directories(test-${diagnostic} PRIVATE ../common ../tools/server ../ggml/include ../vendor)
        target_compile_features(test-${diagnostic} PRIVATE cxx_std_17)
        target_link_libraries(test-${diagnostic} PRIVATE ggml-base Threads::Threads)
        add_test(NAME test-${diagnostic} COMMAND test-${diagnostic})
        set_tests_properties(test-${diagnostic} PROPERTIES LABELS "main cpu diagnostics" TIMEOUT 30)
    endforeach()
    add_executable(test-memory-archive
        test-memory-archive.cpp
        ../common/json.cpp
        ${archive_test_sources})
    target_include_directories(test-memory-archive PRIVATE
        ../src
        ../include
        ../common
        ../tools/server
        ../ggml/include
        ../vendor)
    target_compile_features(test-memory-archive PRIVATE cxx_std_17)
    target_link_libraries(test-memory-archive PRIVATE
        vendor::hash
        ggml-base
        $<$<BOOL:${WIN32}>:${BEE_STORAGE_TEST_CORE}>
        $<$<NOT:$<BOOL:${WIN32}>>:llama>
        llama-memory-sqlite
        llama-memory-miniz)
    if (WIN32)
        add_executable(test-memory-archive-storage rdna2/test-memory-archive-storage.cpp
            ../common/json.cpp ${archive_test_sources})
        target_include_directories(test-memory-archive-storage PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor ../vendor/sqlite)
        target_compile_features(test-memory-archive-storage PRIVATE cxx_std_17)
        target_compile_definitions(test-memory-archive-storage PRIVATE LLAMA_MEMORY_ARCHIVE_TESTING)
        target_link_libraries(test-memory-archive-storage PRIVATE vendor::hash ggml-base llama-storage-test-core llama-memory-sqlite llama-memory-miniz)
        add_test(NAME test-memory-archive-storage COMMAND test-memory-archive-storage)
        set_tests_properties(test-memory-archive-storage PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR} LABELS "main cpu storage" TIMEOUT 120)
        add_executable(test-tool-replay rdna2/test-tool-replay.cpp
            ../common/json.cpp ${archive_test_sources} ../tools/server/server-tool-replay.cpp)
        target_include_directories(test-tool-replay PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
        target_compile_features(test-tool-replay PRIVATE cxx_std_17)
        target_link_libraries(test-tool-replay PRIVATE vendor::hash ggml-base llama-storage-test-core llama-memory-sqlite llama-memory-miniz)
        add_test(NAME test-tool-replay COMMAND test-tool-replay)
        set_tests_properties(test-tool-replay PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR} LABELS "main cpu storage replay" TIMEOUT 120 SKIP_RETURN_CODE 77)
    endif()
    add_test(NAME test-memory-archive COMMAND test-memory-archive)
    set_tests_properties(test-memory-archive PROPERTIES
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
    foreach(component archive-source-scan archive-source-stream archive-text-range archive-index-manifest archive-index-lifecycle)
        add_executable(test-${component} rdna2/test-${component}.cpp
            ../common/json.cpp ${archive_test_sources})
        target_include_directories(test-${component} PRIVATE
            ../src ../include ../common ../tools/server ../ggml/include ../vendor)
        target_compile_features(test-${component} PRIVATE cxx_std_17)
        target_link_libraries(test-${component} PRIVATE vendor::hash ggml-base
            $<$<BOOL:${WIN32}>:${BEE_STORAGE_TEST_CORE}>
            $<$<NOT:$<BOOL:${WIN32}>>:llama>
            llama-memory-sqlite llama-memory-miniz)
        add_test(NAME test-${component} COMMAND test-${component})
        set_tests_properties(test-${component} PROPERTIES
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
            LABELS "main cpu archive" TIMEOUT 180 SKIP_RETURN_CODE 77)
    endforeach()
    add_executable(test-archive-replay-memo rdna2/test-archive-replay-memo.cpp
        ../common/json.cpp ${archive_test_sources}
        ../tools/server/server-replay-memo.cpp)
    target_include_directories(test-archive-replay-memo PRIVATE
        ../src ../include ../common ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-archive-replay-memo PRIVATE cxx_std_17)
    target_link_libraries(test-archive-replay-memo PRIVATE llama-common vendor::hash ggml-base
        $<$<BOOL:${WIN32}>:${BEE_STORAGE_TEST_CORE}>
        $<$<NOT:$<BOOL:${WIN32}>>:llama>
        llama-memory-sqlite llama-memory-miniz)
    add_test(NAME test-archive-replay-memo COMMAND test-archive-replay-memo)
    set_tests_properties(test-archive-replay-memo PROPERTIES
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        LABELS "main cpu archive replay" TIMEOUT 180 SKIP_RETURN_CODE 77)
    add_executable(test-archive-text-stream rdna2/test-archive-text-stream.cpp)
    target_include_directories(test-archive-text-stream PRIVATE ../common ../tools/server ../vendor)
    target_compile_features(test-archive-text-stream PRIVATE cxx_std_17)
    target_compile_options(test-archive-text-stream PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/UNDEBUG> $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-UNDEBUG>)
    add_test(NAME test-archive-text-stream COMMAND test-archive-text-stream)
    set_tests_properties(test-archive-text-stream PROPERTIES LABELS "main cpu archive" TIMEOUT 120)
    foreach(component disk-suffix-index archive-corpus-index archive-index-store archive-index-request archive-corpus-projection)
        add_executable(test-${component} rdna2/test-${component}.cpp
            ../tools/server/server-disk-suffix-index.cpp ../common/suffix-automaton.cpp)
        target_include_directories(test-${component} PRIVATE
            ../src ../include ../common ../tools/server ../ggml/include ../vendor)
        target_compile_features(test-${component} PRIVATE cxx_std_17)
        target_link_libraries(test-${component} PRIVATE vendor::hash ggml-base
            $<$<BOOL:${WIN32}>:${BEE_STORAGE_TEST_CORE}>
            $<$<NOT:$<BOOL:${WIN32}>>:llama> llama-memory-sqlite llama-memory-miniz)
        add_test(NAME test-${component} COMMAND test-${component})
        set_tests_properties(test-${component} PROPERTIES
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR} LABELS "main cpu archive"
            TIMEOUT 240 SKIP_RETURN_CODE 77)
    endforeach()
    target_sources(test-archive-corpus-index PRIVATE ../common/json.cpp
        ${archive_test_sources} ../tools/server/server-archive-corpus-index.cpp)
    target_sources(test-archive-index-store PRIVATE ../common/json.cpp
        ${archive_test_sources} ../tools/server/server-archive-corpus-index.cpp
        ../tools/server/server-archive-index-store.cpp ../tools/server/server-archive-index-provider.cpp)
    # The provider's opt-in numeric query trace uses the common logging API.
    target_link_libraries(test-archive-index-store PRIVATE llama-common)
    target_sources(test-archive-index-request PRIVATE ../common/json.cpp
        ${archive_test_sources} ../tools/server/server-archive-corpus-index.cpp
        ../tools/server/server-archive-index-store.cpp ../tools/server/server-archive-index-provider.cpp
        ../tools/server/server-archive-index-request.cpp)
    target_link_libraries(test-archive-index-request PRIVATE llama-common)
    target_sources(test-archive-corpus-projection PRIVATE ../common/json.cpp
        ${archive_test_sources} ../tools/server/server-archive-corpus-index.cpp)
    add_executable(test-archive-index-worker rdna2/test-archive-index-worker.cpp)
    target_include_directories(test-archive-index-worker PRIVATE ../tools/server)
    target_compile_features(test-archive-index-worker PRIVATE cxx_std_17)
    target_link_libraries(test-archive-index-worker PRIVATE ${CMAKE_THREAD_LIBS_INIT})
    add_test(NAME test-archive-index-worker COMMAND test-archive-index-worker)
    set_tests_properties(test-archive-index-worker PROPERTIES LABELS "main cpu archive" TIMEOUT 30)
    add_executable(test-native-tool-replay rdna2/test-native-tool-replay.cpp)
    add_executable(test-native-tool-scoped rdna2/test-native-tool-scoped.cpp)
    target_include_directories(test-native-tool-scoped PRIVATE ../common ../tools/server ../include ../ggml/include ../vendor)
    target_compile_features(test-native-tool-scoped PRIVATE cxx_std_17)
    target_link_libraries(test-native-tool-scoped PRIVATE server-context)
    add_test(NAME test-native-tool-scoped COMMAND test-native-tool-scoped "D:/Codex/work")
    set_tests_properties(test-native-tool-scoped PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)
    target_include_directories(test-native-tool-replay PRIVATE ../common ../tools/server ../include ../ggml/include ../vendor)
    target_compile_features(test-native-tool-replay PRIVATE cxx_std_17)
    target_link_libraries(test-native-tool-replay PRIVATE server-context)
    add_test(NAME test-native-tool-replay COMMAND test-native-tool-replay)
    # 300 s: the replay test runs storage calibration and full archive work; under
    # sweep load it has taken 108-119 s against the old 120 s limit (M4 in the
    # 2026-12-21 consistency review), so keep margin instead of flaking the sweep.
    set_tests_properties(test-native-tool-replay PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        LABELS "main cpu replay" TIMEOUT 300 SKIP_RETURN_CODE 77)

    add_executable(test-phase3-phase6-ext
        rdna2/test-phase3-phase6-ext.cpp
        ../tools/server/server-phase3-guard.cpp
        ../tools/server/server-speculative-extensions.cpp
        ../tools/server/server-file-clone.cpp)
    target_include_directories(test-phase3-phase6-ext PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-phase3-phase6-ext PRIVATE cxx_std_17)
    target_link_libraries(test-phase3-phase6-ext PRIVATE vendor::hash ggml-base llama-memory-miniz Threads::Threads)
    if (WIN32)
        target_link_libraries(test-phase3-phase6-ext PRIVATE dxgi psapi wbemuuid ole32 oleaut32)
    endif()
    add_test(NAME test-phase3-phase6-ext COMMAND test-phase3-phase6-ext)
    set_tests_properties(test-phase3-phase6-ext PROPERTIES LABELS "main cpu rdna2" TIMEOUT 120)

    add_executable(test-moe-fit rdna2/test-moe-fit.cpp)
    target_include_directories(test-moe-fit PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-moe-fit PRIVATE cxx_std_17)
    target_link_libraries(test-moe-fit PRIVATE llama-common Threads::Threads)
    add_test(NAME test-moe-fit COMMAND test-moe-fit)
    set_tests_properties(test-moe-fit PROPERTIES LABELS "main cpu rdna2" TIMEOUT 120)

    add_executable(test-moe-routing rdna2/test-moe-routing.cpp)
    target_include_directories(test-moe-routing PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-moe-routing PRIVATE cxx_std_17)
    target_link_libraries(test-moe-routing PRIVATE llama-common Threads::Threads)
    add_test(NAME test-moe-routing COMMAND test-moe-routing)
    set_tests_properties(test-moe-routing PROPERTIES LABELS "main cpu rdna2" TIMEOUT 120)

    add_executable(test-moe-router-delta rdna2/test-moe-router-delta.cpp ../src/moe-router-delta.cpp ../vendor/hash/sha256/sha256.c)
    target_include_directories(test-moe-router-delta PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor ../vendor/hash)
    target_compile_features(test-moe-router-delta PRIVATE cxx_std_17)
    target_link_libraries(test-moe-router-delta PRIVATE llama-common Threads::Threads)
    add_test(NAME test-moe-router-delta COMMAND test-moe-router-delta)
    set_tests_properties(test-moe-router-delta PROPERTIES LABELS "main cpu rdna2" TIMEOUT 120)

    add_executable(test-memory-safety-intelligence
        rdna2/test-memory-safety-intelligence.cpp
        ../tools/server/server-memory-intelligence.cpp
        ../tools/server/server-agent-safety.cpp
        ../tools/server/server-argument-domain.cpp)
    target_include_directories(test-memory-safety-intelligence PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor ../vendor/sqlite)
    target_compile_features(test-memory-safety-intelligence PRIVATE cxx_std_17)
    target_link_libraries(test-memory-safety-intelligence PRIVATE vendor::hash ggml-base llama-common llama-memory-sqlite Threads::Threads)
    if (WIN32)
        target_link_libraries(test-memory-safety-intelligence PRIVATE crypt32)
    endif()
    add_test(NAME test-memory-safety-intelligence COMMAND test-memory-safety-intelligence)
    set_tests_properties(test-memory-safety-intelligence PROPERTIES LABELS "main cpu rdna2" TIMEOUT 120)

    add_executable(test-crepair-dispatch
        rdna2/test-crepair-dispatch.cpp
        ../tools/server/server-agent-safety.cpp
        ../tools/server/server-argument-domain.cpp)
    target_include_directories(test-crepair-dispatch PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-crepair-dispatch PRIVATE cxx_std_17)
    target_link_libraries(test-crepair-dispatch PRIVATE vendor::hash ggml-base llama-common Threads::Threads)
    if (WIN32)
        target_link_libraries(test-crepair-dispatch PRIVATE bcrypt)
    endif()
    add_test(NAME test-crepair-dispatch COMMAND test-crepair-dispatch)
    set_tests_properties(test-crepair-dispatch PROPERTIES LABELS "main cpu rdna2 safety" TIMEOUT 30)

    add_executable(test-agent-ledger-persistence
        rdna2/test-agent-ledger-persistence.cpp
        ../tools/server/server-agent-safety.cpp
        ../tools/server/server-argument-domain.cpp)
    target_include_directories(test-agent-ledger-persistence PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-agent-ledger-persistence PRIVATE cxx_std_17)
    target_link_libraries(test-agent-ledger-persistence PRIVATE vendor::hash ggml-base llama-common Threads::Threads)
    if (WIN32)
        target_link_libraries(test-agent-ledger-persistence PRIVATE bcrypt)
    endif()
    add_test(NAME test-agent-ledger-persistence COMMAND test-agent-ledger-persistence "${CMAKE_CURRENT_BINARY_DIR}/agent-ledger-test-data")
    set_tests_properties(test-agent-ledger-persistence PROPERTIES LABELS "main cpu rdna2 safety ledger" TIMEOUT 30)

    add_executable(test-workspace-os-ipc
        rdna2/test-workspace-os-ipc.cpp
        ../tools/server/server-workspace-index.cpp
        ../tools/server/server-ts-code-intel.cpp
        ../tools/server/server-os-ipc.cpp)
    target_include_directories(test-workspace-os-ipc PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-workspace-os-ipc PRIVATE cxx_std_17)
    target_link_libraries(test-workspace-os-ipc PRIVATE vendor::hash vendor::tree-sitter ggml-base llama-memory-sqlite llama-memory-miniz Threads::Threads)
    if (WIN32)
        target_link_libraries(test-workspace-os-ipc PRIVATE d3d11 dxgi user32 gdi32 ole32 oleaut32 uiautomationcore winhttp bcrypt psapi)
    endif()
    add_test(NAME test-workspace-os-ipc COMMAND test-workspace-os-ipc)
    set_tests_properties(test-workspace-os-ipc PROPERTIES LABELS "main cpu rdna2" TIMEOUT 120)

    # 1181 - Edge over CDP end to end: a real installed Edge (headless) driven
    # through the runtime's EdgeCdpClient - target discovery, evaluate,
    # navigate and screenshot. Skips cleanly when msedge.exe is absent.
    add_executable(test-edge-cdp
        rdna2/test-edge-cdp.cpp
        ../tools/server/server-os-ipc.cpp)
    target_include_directories(test-edge-cdp PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-edge-cdp PRIVATE cxx_std_17)
    target_link_libraries(test-edge-cdp PRIVATE vendor::hash ggml-base llama-memory-sqlite llama-memory-miniz Threads::Threads ws2_32)
    if (WIN32)
        target_link_libraries(test-edge-cdp PRIVATE d3d11 dxgi user32 gdi32 ole32 oleaut32 uiautomationcore winhttp bcrypt psapi)
    endif()
    add_test(NAME test-edge-cdp COMMAND test-edge-cdp)
    set_tests_properties(test-edge-cdp PROPERTIES LABELS "main cpu rdna2" TIMEOUT 180)

    # 126 - glance: structured text first, vision only as the fallback.
    add_executable(test-glance
        rdna2/test-glance.cpp
        ../tools/server/server-os-ipc.cpp
        ../tools/server/server-media-cache.cpp)
    target_include_directories(test-glance PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-glance PRIVATE cxx_std_17)
    target_link_libraries(test-glance PRIVATE vendor::hash ggml-base llama-memory-sqlite llama-memory-miniz Threads::Threads ws2_32)
    if (WIN32)
        target_link_libraries(test-glance PRIVATE d3d11 dxgi user32 gdi32 ole32 oleaut32 uiautomationcore winhttp bcrypt psapi)
    endif()
    add_test(NAME test-glance COMMAND test-glance)
    set_tests_properties(test-glance PROPERTIES LABELS "main cpu rdna2" TIMEOUT 120)

    add_executable(test-confined-process
        rdna2/test-confined-process.cpp
        ../tools/server/server-os-ipc.cpp)
    target_include_directories(test-confined-process PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-confined-process PRIVATE cxx_std_17)
    target_link_libraries(test-confined-process PRIVATE vendor::hash ggml-base llama-memory-sqlite llama-memory-miniz Threads::Threads)
    if (WIN32)
        target_link_libraries(test-confined-process PRIVATE d3d11 dxgi user32 gdi32 ole32 oleaut32 uiautomationcore winhttp bcrypt psapi)
    endif()
    add_test(NAME test-confined-process COMMAND test-confined-process)
    set_tests_properties(test-confined-process PROPERTIES LABELS "main cpu rdna2" TIMEOUT 120)

    add_executable(test-lm-head-slice rdna2/test-lm-head-slice.cpp)
    target_include_directories(test-lm-head-slice PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-lm-head-slice PRIVATE cxx_std_17)
    target_link_libraries(test-lm-head-slice PRIVATE ggml-base llama llama-common Threads::Threads)
    add_test(NAME test-lm-head-slice COMMAND test-lm-head-slice ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf)
    set_tests_properties(test-lm-head-slice PROPERTIES LABELS "main cpu rdna2" TIMEOUT 120)

    add_executable(test-sssd-gate rdna2/test-sssd-gate.cpp)
    target_include_directories(test-sssd-gate PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-sssd-gate PRIVATE cxx_std_17)
    target_link_libraries(test-sssd-gate PRIVATE llama-common)
    add_test(NAME test-sssd-gate COMMAND test-sssd-gate)
    set_tests_properties(test-sssd-gate PROPERTIES LABELS "main cpu rdna2" TIMEOUT 120)

    # 120 - default-path tok/s audit enforcement: no tok/s-cost feature may be
    # engaged with its environment variable unset. Uses the 0.5B CPU model when
    # it is present on this host. Registered unconditionally: the binary
    # self-skips with exit 77 when the host-local fixture model is absent (a
    # configure-time EXISTS guard silently dropped this test entirely when
    # the file was removed after configure).
    add_executable(test-default-path-audit
        rdna2/test-default-path-audit.cpp
        ../tools/server/server-beacon-kv.cpp
        ../tools/server/server-paged-kv.cpp)
    target_include_directories(test-default-path-audit PRIVATE ../common ../src ../include ../tools/server ../tools/mtmd ../ggml/include ../vendor)
    target_compile_features(test-default-path-audit PRIVATE cxx_std_17)
    target_link_libraries(test-default-path-audit PRIVATE llama llama-common mtmd Threads::Threads)
    add_test(NAME test-default-path-audit
        COMMAND test-default-path-audit "D:/models/qwen2.5-0.5b-instruct-q4_k_m.gguf")
    set_tests_properties(test-default-path-audit PROPERTIES LABELS "main cpu rdna2" TIMEOUT 300 SKIP_RETURN_CODE 77)

    add_executable(test-runtime-safety-http rdna2/test-runtime-safety-http.cpp)
    target_include_directories(test-runtime-safety-http PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-runtime-safety-http PRIVATE cxx_std_17)
    target_link_libraries(test-runtime-safety-http PRIVATE server-context)
    add_test(NAME test-runtime-safety-http COMMAND test-runtime-safety-http)
    set_tests_properties(test-runtime-safety-http PROPERTIES LABELS "main cpu rdna2 safety http" TIMEOUT 120)

    # The consolidated runtime surface: one /v1/runtime path, op dispatch,
    # the generated index, argument validation and the logs op roundtrip.
    add_executable(test-runtime-op-dispatch rdna2/test-runtime-op-dispatch.cpp)
    target_include_directories(test-runtime-op-dispatch PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-runtime-op-dispatch PRIVATE cxx_std_17)
    target_compile_definitions(test-runtime-op-dispatch PRIVATE
        LLAMA_TEST_BINARY_DIR="${CMAKE_CURRENT_BINARY_DIR}")
    target_link_libraries(test-runtime-op-dispatch PRIVATE server-context)
    add_test(NAME test-runtime-op-dispatch COMMAND test-runtime-op-dispatch)
    set_tests_properties(test-runtime-op-dispatch PROPERTIES LABELS "main cpu rdna2 runtime http" TIMEOUT 120)

    # 1204 resident-weight / idle-snapshot scrub lifecycle.
    add_executable(test-weight-scrubber rdna2/test-weight-scrubber.cpp)
    target_include_directories(test-weight-scrubber PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-weight-scrubber PRIVATE cxx_std_17)
    target_link_libraries(test-weight-scrubber PRIVATE server-context)
    add_test(NAME test-weight-scrubber COMMAND test-weight-scrubber)
    set_tests_properties(test-weight-scrubber PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    # 1211 - real CPU embedding + reranker retrieval stage over the archive.
    add_executable(test-cpu-embedding-retrieval rdna2/test-cpu-embedding-retrieval.cpp)
    target_include_directories(test-cpu-embedding-retrieval PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-cpu-embedding-retrieval PRIVATE cxx_std_17)
    target_link_libraries(test-cpu-embedding-retrieval PRIVATE server-context)
    add_test(NAME test-cpu-embedding-retrieval COMMAND test-cpu-embedding-retrieval)
    set_tests_properties(test-cpu-embedding-retrieval PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 600)

    add_executable(test-skill-rating-http rdna2/test-skill-rating-http.cpp)
    target_include_directories(test-skill-rating-http PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-skill-rating-http PRIVATE cxx_std_17)
    target_link_libraries(test-skill-rating-http PRIVATE server-context)
    add_test(NAME test-skill-rating-http COMMAND test-skill-rating-http "D:/Codex/work")
    set_tests_properties(test-skill-rating-http PROPERTIES LABELS "main cpu rdna2 runtime http" TIMEOUT 120)

    add_executable(test-runtime-dashboard rdna2/test-runtime-dashboard.cpp)
    target_include_directories(test-runtime-dashboard PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-runtime-dashboard PRIVATE cxx_std_17)
    add_test(NAME test-runtime-dashboard COMMAND test-runtime-dashboard)
    set_tests_properties(test-runtime-dashboard PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    # 1190 - Argus mission runtime: role ownership, bounded loop, admission
    # pipeline and durable reload, compiled from its own sources.
    add_executable(test-argus-mission
        rdna2/test-argus-mission.cpp
        ../tools/server/server-argus.cpp
        ../tools/server/server-agent-safety.cpp
        ../tools/server/server-argument-domain.cpp)
    target_include_directories(test-argus-mission PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-argus-mission PRIVATE cxx_std_17)
    target_link_libraries(test-argus-mission PRIVATE vendor::hash ggml-base llama-common Threads::Threads)
    if (WIN32)
        target_link_libraries(test-argus-mission PRIVATE bcrypt)
    endif()
    add_test(NAME test-argus-mission COMMAND test-argus-mission "${CMAKE_CURRENT_BINARY_DIR}/argus-test-data")
    set_tests_properties(test-argus-mission PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    # Argus HUD client-agnostic activity counter + SSE event bus.
    add_executable(test-runtime-activity
        rdna2/test-runtime-activity.cpp
        ../tools/server/server-activity.cpp)
    target_include_directories(test-runtime-activity PRIVATE ../tools/server)
    target_compile_features(test-runtime-activity PRIVATE cxx_std_17)
    target_link_libraries(test-runtime-activity PRIVATE Threads::Threads)
    add_test(NAME test-runtime-activity COMMAND test-runtime-activity)
    set_tests_properties(test-runtime-activity PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 60)

    # 1191 - Argus governments and multi-government sweeps: durable registry,
    # validation, shared-model accounting, sweep order/failure/abort through
    # the scripted loader/query seam.
    add_executable(test-argus-government
        rdna2/test-argus-government.cpp
        ../tools/server/server-argus.cpp
        ../tools/server/server-agent-safety.cpp
        ../tools/server/server-argument-domain.cpp)
    target_include_directories(test-argus-government PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-argus-government PRIVATE cxx_std_17)
    target_link_libraries(test-argus-government PRIVATE vendor::hash ggml-base llama-common Threads::Threads)
    if (WIN32)
        target_link_libraries(test-argus-government PRIVATE bcrypt)
    endif()
    add_test(NAME test-argus-government COMMAND test-argus-government "${CMAKE_CURRENT_BINARY_DIR}/argus-government-test-data")
    set_tests_properties(test-argus-government PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    # 1210 - OTLP/HTTP JSON encoding, W3C ids and the bounded exporter queue.
    add_executable(test-otel-export rdna2/test-otel-export.cpp)
    target_include_directories(test-otel-export PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-otel-export PRIVATE cxx_std_17)
    add_test(NAME test-otel-export COMMAND test-otel-export)
    set_tests_properties(test-otel-export PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 60)

    # 1209 - calibrated ETA estimation, honesty rules and queue projection.
    add_executable(test-eta-estimator rdna2/test-eta-estimator.cpp)
    target_include_directories(test-eta-estimator PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-eta-estimator PRIVATE cxx_std_17)
    add_test(NAME test-eta-estimator COMMAND test-eta-estimator)
    set_tests_properties(test-eta-estimator PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 30)

    add_executable(test-runtime-extended-tools rdna2/test-runtime-extended-tools.cpp)
    add_executable(test-experience-habit-host rdna2/test-experience-habit-host.cpp)
    target_include_directories(test-experience-habit-host PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor ../vendor/sqlite)
    target_compile_features(test-experience-habit-host PRIVATE cxx_std_17)
    target_link_libraries(test-experience-habit-host PRIVATE server-context)
    add_test(NAME test-experience-habit-host COMMAND test-experience-habit-host "${CMAKE_CURRENT_BINARY_DIR}/experience-habit-host-fixture")
    set_tests_properties(test-experience-habit-host PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)
    add_executable(test-archive-maintenance-host rdna2/test-archive-maintenance-host.cpp)
    target_include_directories(test-archive-maintenance-host PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor ../vendor/sqlite)
    target_compile_features(test-archive-maintenance-host PRIVATE cxx_std_17)
    target_link_libraries(test-archive-maintenance-host PRIVATE server-context)
    add_test(NAME test-archive-maintenance-host COMMAND test-archive-maintenance-host "${CMAKE_CURRENT_BINARY_DIR}/archive-maintenance-host-fixture")
    set_tests_properties(test-archive-maintenance-host PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)
    add_executable(test-autonomous-archive-host rdna2/test-autonomous-archive-host.cpp)
    target_include_directories(test-autonomous-archive-host PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor ../vendor/sqlite)
    target_compile_features(test-autonomous-archive-host PRIVATE cxx_std_17)
    target_link_libraries(test-autonomous-archive-host PRIVATE server-context)
    add_test(NAME test-autonomous-archive-host COMMAND test-autonomous-archive-host "${CMAKE_CURRENT_BINARY_DIR}/archive-autonomous-host-fixtures")
    set_tests_properties(test-autonomous-archive-host PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)
    add_executable(test-router-archive-service rdna2/test-router-archive-service.cpp)
    target_include_directories(test-router-archive-service PRIVATE ../tools/server)
    target_compile_features(test-router-archive-service PRIVATE cxx_std_17)
    target_link_libraries(test-router-archive-service PRIVATE Threads::Threads)
    add_test(NAME test-router-archive-service COMMAND test-router-archive-service)
    set_tests_properties(test-router-archive-service PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 30)
    if (WIN32)
        add_executable(test-server-tool-isolation test-server-tool-isolation.cpp ../tools/server/server-tool-isolation.cpp)
        target_include_directories(test-server-tool-isolation PRIVATE ../tools/server ../vendor)
        target_compile_features(test-server-tool-isolation PRIVATE cxx_std_17)
        target_link_libraries(test-server-tool-isolation PRIVATE vendor::nlohmann userenv advapi32 ole32 ws2_32)
        if (MSVC OR CMAKE_CXX_SIMULATE_ID STREQUAL "MSVC")
            set_property(TARGET test-server-tool-isolation PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
        endif()
        add_test(NAME test-server-tool-isolation COMMAND test-server-tool-isolation "${CMAKE_CURRENT_BINARY_DIR}/tool-isolation-fixture")
        set_tests_properties(test-server-tool-isolation PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)
        add_executable(test-skill-python-isolation rdna2/test-skill-python-isolation.cpp ../tools/server/server-tool-isolation.cpp)
        target_include_directories(test-skill-python-isolation PRIVATE ../tools/server ../vendor)
        target_compile_features(test-skill-python-isolation PRIVATE cxx_std_17)
        target_link_libraries(test-skill-python-isolation PRIVATE vendor::nlohmann userenv advapi32 ole32 ws2_32 bcrypt)
        if (MSVC OR CMAKE_CXX_SIMULATE_ID STREQUAL "MSVC")
            set_property(TARGET test-skill-python-isolation PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
        endif()
        if (DEFINED ENV{LLAMA_RUNTIME_PYTHON} AND EXISTS "$ENV{LLAMA_RUNTIME_PYTHON}")
            add_test(NAME test-skill-python-isolation COMMAND test-skill-python-isolation
                "${CMAKE_CURRENT_BINARY_DIR}/skill-python-isolation-fixture" "$ENV{LLAMA_RUNTIME_PYTHON}")
            set_tests_properties(test-skill-python-isolation PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 180)
        endif()
        add_executable(test-server-tool-isolation-recovery test-server-tool-isolation-recovery.cpp ../tools/server/server-tool-isolation.cpp)
        target_include_directories(test-server-tool-isolation-recovery PRIVATE ../tools/server ../vendor)
        target_compile_features(test-server-tool-isolation-recovery PRIVATE cxx_std_17)
        target_link_libraries(test-server-tool-isolation-recovery PRIVATE vendor::nlohmann userenv advapi32 ole32)
        if (MSVC OR CMAKE_CXX_SIMULATE_ID STREQUAL "MSVC")
            set_property(TARGET test-server-tool-isolation-recovery PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
        endif()
        add_test(NAME test-server-tool-isolation-recovery COMMAND test-server-tool-isolation-recovery "${CMAKE_CURRENT_BINARY_DIR}/tool-isolation-recovery-fixture")
        set_tests_properties(test-server-tool-isolation-recovery PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)
        add_executable(test-isolated-tool-evolution-host rdna2/test-isolated-tool-evolution-host.cpp)
        target_include_directories(test-isolated-tool-evolution-host PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
        target_compile_features(test-isolated-tool-evolution-host PRIVATE cxx_std_17)
        target_link_libraries(test-isolated-tool-evolution-host PRIVATE server-context)
        add_dependencies(test-isolated-tool-evolution-host llama-tool-worker)
        add_test(NAME test-isolated-tool-evolution-host COMMAND test-isolated-tool-evolution-host
            "${CMAKE_CURRENT_BINARY_DIR}/isolated-tool-evolution-fixture" "$<TARGET_FILE:llama-tool-worker>")
        set_tests_properties(test-isolated-tool-evolution-host PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 300)
        add_executable(test-mediated-tool-evolution-host rdna2/test-mediated-tool-evolution-host.cpp)
        target_include_directories(test-mediated-tool-evolution-host PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
        target_compile_features(test-mediated-tool-evolution-host PRIVATE cxx_std_17)
        target_link_libraries(test-mediated-tool-evolution-host PRIVATE server-context)
        add_dependencies(test-mediated-tool-evolution-host llama-tool-worker)
        add_test(NAME test-mediated-tool-evolution-host COMMAND test-mediated-tool-evolution-host
            "${CMAKE_CURRENT_BINARY_DIR}/mediated-tool-evolution-fixture" "$<TARGET_FILE:llama-tool-worker>")
        set_tests_properties(test-mediated-tool-evolution-host PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 300)
        if (WIN32)
            set(_tool_test_env "LLAMA_TOOL_JSON_HEADER=${PROJECT_SOURCE_DIR}/vendor/nlohmann/json.hpp")
            if (DEFINED ENV{LLAMA_TOOL_LLVM_ROOT} AND EXISTS "$ENV{LLAMA_TOOL_LLVM_ROOT}")
                list(APPEND _tool_test_env "LLAMA_TOOL_LLVM_ROOT=$ENV{LLAMA_TOOL_LLVM_ROOT}")
            elseif (EXISTS "${PROJECT_SOURCE_DIR}/../deps/rocm-10.2/lib/llvm")
                list(APPEND _tool_test_env "LLAMA_TOOL_LLVM_ROOT=${PROJECT_SOURCE_DIR}/../deps/rocm-10.2/lib/llvm")
            endif()
            if (DEFINED ENV{LLAMA_TOOL_MSVC_ROOT} AND EXISTS "$ENV{LLAMA_TOOL_MSVC_ROOT}")
                list(APPEND _tool_test_env "LLAMA_TOOL_MSVC_ROOT=$ENV{LLAMA_TOOL_MSVC_ROOT}")
            endif()
            if (DEFINED ENV{LLAMA_TOOL_SDK_ROOT} AND EXISTS "$ENV{LLAMA_TOOL_SDK_ROOT}")
                list(APPEND _tool_test_env "LLAMA_TOOL_SDK_ROOT=$ENV{LLAMA_TOOL_SDK_ROOT}")
            endif()
            if (DEFINED ENV{LLAMA_TOOL_SDK_VERSION} AND NOT "$ENV{LLAMA_TOOL_SDK_VERSION}" STREQUAL "")
                list(APPEND _tool_test_env "LLAMA_TOOL_SDK_VERSION=$ENV{LLAMA_TOOL_SDK_VERSION}")
            endif()
            set_tests_properties(test-isolated-tool-evolution-host test-mediated-tool-evolution-host PROPERTIES
                ENVIRONMENT "${_tool_test_env}")
        endif()
    endif()
    add_executable(test-runtime-execution-receipts rdna2/test-runtime-execution-receipts.cpp)
    target_include_directories(test-runtime-execution-receipts PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-runtime-execution-receipts PRIVATE cxx_std_17)
    target_link_libraries(test-runtime-execution-receipts PRIVATE server-context)
    add_test(NAME test-runtime-execution-receipts COMMAND test-runtime-execution-receipts "${CMAKE_CURRENT_BINARY_DIR}/runtime-execution-receipts-fixture")
    set_tests_properties(test-runtime-execution-receipts PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 180)
    target_include_directories(test-runtime-extended-tools PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-runtime-extended-tools PRIVATE cxx_std_17)
    target_link_libraries(test-runtime-extended-tools PRIVATE server-context)
    add_test(NAME test-runtime-extended-tools COMMAND test-runtime-extended-tools "${CMAKE_CURRENT_SOURCE_DIR}/../skills")
    set_tests_properties(test-runtime-extended-tools PROPERTIES LABELS "main cpu rdna2 runtime tools telemetry" TIMEOUT 180)

    # 1110 - the kv cell tool path must never hold state_mu_ across its
    # model-thread round trip (deadlock regression).
    add_executable(test-kv-cell-tool-lock rdna2/test-kv-cell-tool-lock.cpp)
    target_include_directories(test-kv-cell-tool-lock PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-kv-cell-tool-lock PRIVATE cxx_std_17)
    target_link_libraries(test-kv-cell-tool-lock PRIVATE server-context)
    add_test(NAME test-kv-cell-tool-lock COMMAND test-kv-cell-tool-lock)
    set_tests_properties(test-kv-cell-tool-lock PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)

    # 1223 - route-level API surface probe (CPU-only live server, tiny model).
    # Skips when the tiny model or the server binary is absent.
    if (WIN32 AND LLAMA_BUILD_SERVER)
        get_filename_component(_llvm_bin "${CMAKE_CXX_COMPILER}" DIRECTORY)
        get_filename_component(_llvm_dir "${_llvm_bin}" DIRECTORY)
        get_filename_component(_lib_dir "${_llvm_dir}" DIRECTORY)
        get_filename_component(_rocm_root "${_lib_dir}" DIRECTORY)
        set(_rocm_bin "${_rocm_root}/bin")
        if (NOT EXISTS "${_rocm_bin}")
            set(_rocm_bin "")
        endif()
        add_test(NAME test-api-surface-cpu
            COMMAND powershell -NoProfile -ExecutionPolicy Bypass -File
                "${CMAKE_CURRENT_SOURCE_DIR}/rdna2/test-api-surface-cpu.ps1"
                -Server "$<TARGET_FILE:llama-server>"
                -Model "${CMAKE_BINARY_DIR}/stories15M-q4_0.gguf"
                -ToolchainBin "${_rocm_bin}"
                -OutDir "${CMAKE_CURRENT_BINARY_DIR}/api-surface-receipts")
        set_tests_properties(test-api-surface-cpu PROPERTIES
            LABELS "main cpu rdna2 runtime tools" TIMEOUT 600 SKIP_RETURN_CODE 77)
    endif()

    add_executable(test-code-exec rdna2/test-code-exec.cpp)
    target_include_directories(test-code-exec PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-code-exec PRIVATE cxx_std_17)
    target_link_libraries(test-code-exec PRIVATE server-context)
    add_test(NAME test-code-exec COMMAND test-code-exec)
    set_tests_properties(test-code-exec PROPERTIES LABELS "main cpu rdna2 runtime tools"
        TIMEOUT 120 SKIP_RETURN_CODE 77)

    # 1182 - code intelligence: real tree-sitter AST symbols/edges for Python,
    # the repo map built from them, diagnostics feedback after an edit, and
    # git-delta consumption on a real working tree.
    add_executable(test-code-intelligence
        rdna2/test-code-intelligence.cpp
        ../tools/server/server-workspace-index.cpp
        ../tools/server/server-ts-code-intel.cpp)
    target_include_directories(test-code-intelligence PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-code-intelligence PRIVATE cxx_std_17)
    target_link_libraries(test-code-intelligence PRIVATE vendor::hash vendor::tree-sitter ggml-base llama-memory-sqlite llama-memory-miniz Threads::Threads)
    add_test(NAME test-code-intelligence COMMAND test-code-intelligence)
    set_tests_properties(test-code-intelligence PROPERTIES LABELS "main cpu rdna2" TIMEOUT 120)

    add_executable(test-workspace-index-bounds
        rdna2/test-workspace-index-bounds.cpp
        ../tools/server/server-workspace-index.cpp
        ../tools/server/server-ts-code-intel.cpp)
    target_include_directories(test-workspace-index-bounds PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor ../vendor/sqlite)
    target_compile_features(test-workspace-index-bounds PRIVATE cxx_std_17)
    target_link_libraries(test-workspace-index-bounds PRIVATE vendor::hash vendor::tree-sitter ggml-base llama-memory-sqlite llama-memory-miniz Threads::Threads)
    add_test(NAME test-workspace-index-bounds COMMAND test-workspace-index-bounds)
    set_tests_properties(test-workspace-index-bounds PROPERTIES LABELS "main cpu rdna2" TIMEOUT 60)

    # 1182 - LSP-grade parsing: the bounded language-server client feeding the
    # workspace index diagnostics channel, driven by the Python stub fixture.
    if (Python3_EXECUTABLE)
        add_executable(test-lsp-code-intelligence
            rdna2/test-lsp-code-intelligence.cpp
            ../tools/server/server-lsp-client.cpp
            ../tools/server/server-workspace-index.cpp
            ../tools/server/server-ts-code-intel.cpp)
        target_include_directories(test-lsp-code-intelligence PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
        target_compile_features(test-lsp-code-intelligence PRIVATE cxx_std_17)
        target_link_libraries(test-lsp-code-intelligence PRIVATE vendor::hash vendor::tree-sitter ggml-base llama-memory-sqlite llama-memory-miniz llama-common Threads::Threads)
        target_compile_definitions(test-lsp-code-intelligence PRIVATE
            LLAMA_TEST_PYTHON_EXECUTABLE="${LLAMA_TEST_PYTHON_EXECUTABLE_PATH}"
            LLAMA_TEST_LSP_STUB="${PROJECT_SOURCE_DIR}/tools/server/tests/fixtures/lsp_stub_server.py")
        add_test(NAME test-lsp-code-intelligence COMMAND test-lsp-code-intelligence)
        set_tests_properties(test-lsp-code-intelligence PROPERTIES LABELS "main cpu rdna2" TIMEOUT 120)
    endif()

    # 1134 - persona by adapter: per-request/per-skill selection, order-sensitive
    # adapter identity bound into snapshot keys, and the checkpoint lifecycle.
    add_executable(test-persona-adapters
        rdna2/test-persona-adapters.cpp
        ../tools/server/server-persona-adapters.cpp
        ../tools/server/server-checkpoint-registry.cpp)
    target_include_directories(test-persona-adapters PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-persona-adapters PRIVATE cxx_std_17)
    target_link_libraries(test-persona-adapters PRIVATE vendor::hash llama-common Threads::Threads)
    add_test(NAME test-persona-adapters COMMAND test-persona-adapters)
    set_tests_properties(test-persona-adapters PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 60)

    # 1245 - Beyond: anisotropic non-uniform 4-bit quantization; reconstruction
    # error against standard Q4_0 and a same-format uniform-level baseline.
    add_executable(test-beyond-quant rdna2/test-beyond-quant.cpp)
    target_include_directories(test-beyond-quant PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-beyond-quant PRIVATE cxx_std_17)
    target_link_libraries(test-beyond-quant PRIVATE ggml-base llama-common Threads::Threads)
    add_test(NAME test-beyond-quant COMMAND test-beyond-quant)
    set_tests_properties(test-beyond-quant PROPERTIES LABELS "main cpu rdna2" TIMEOUT 60)

    # 1246 - neurosymbolic boundary: untrusted model text -> closed-schema
    # intent -> deterministic Datalog/DPLL execution.
    add_executable(test-neurosymbolic
        rdna2/test-neurosymbolic.cpp
        ../tools/server/server-neurosymbolic.cpp
        ../tools/server/server-agent-safety.cpp
        ../tools/server/server-argument-domain.cpp)
    target_include_directories(test-neurosymbolic PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-neurosymbolic PRIVATE cxx_std_17)
    target_link_libraries(test-neurosymbolic PRIVATE vendor::hash ggml-base llama-common Threads::Threads)
    if (WIN32)
        target_link_libraries(test-neurosymbolic PRIVATE bcrypt)
    endif()
    add_test(NAME test-neurosymbolic COMMAND test-neurosymbolic)
    set_tests_properties(test-neurosymbolic PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 60)

    add_executable(test-effort-dial rdna2/test-effort-dial.cpp)
    target_include_directories(test-effort-dial PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-effort-dial PRIVATE cxx_std_17)
    add_test(NAME test-effort-dial COMMAND test-effort-dial)
    set_tests_properties(test-effort-dial PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 30)

    add_executable(test-best-of-n-runtime rdna2/test-best-of-n-runtime.cpp)
    target_include_directories(test-best-of-n-runtime PRIVATE ../tools/server ../vendor)
    target_compile_features(test-best-of-n-runtime PRIVATE cxx_std_17)
    target_link_libraries(test-best-of-n-runtime PRIVATE vendor::hash)
    add_test(NAME test-best-of-n-runtime COMMAND test-best-of-n-runtime)
    set_tests_properties(test-best-of-n-runtime PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 30)

    add_executable(test-tool-output-shaper rdna2/test-tool-output-shaper.cpp)
    target_include_directories(test-tool-output-shaper PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-tool-output-shaper PRIVATE cxx_std_17)
    target_link_libraries(test-tool-output-shaper PRIVATE server-context)
    add_test(NAME test-tool-output-shaper COMMAND test-tool-output-shaper)
    set_tests_properties(test-tool-output-shaper PROPERTIES LABELS "main cpu rdna2 runtime tools" TIMEOUT 60)

    # Activation steering (CAA-style) hook. Uses the small CPU model fixture.
    add_executable(test-activation-steering rdna2/test-activation-steering.cpp)
    target_include_directories(test-activation-steering PRIVATE ../common ../src ../include ../ggml/include ../vendor)
    target_compile_features(test-activation-steering PRIVATE cxx_std_17)
    target_link_libraries(test-activation-steering PRIVATE llama llama-common ggml-base Threads::Threads)
    add_test(NAME test-activation-steering COMMAND test-activation-steering "${CMAKE_BINARY_DIR}/stories15M-q4_0.gguf")
    set_tests_properties(test-activation-steering PROPERTIES LABELS "main cpu rdna2 steering" TIMEOUT 300)

    # Jacobi / Lookahead fixed-point iteration. Uses the small CPU model fixture.
    add_executable(test-jacobi-lookahead rdna2/test-jacobi-lookahead.cpp)
    target_include_directories(test-jacobi-lookahead PRIVATE ../common ../src ../include ../ggml/include ../vendor)
    target_compile_features(test-jacobi-lookahead PRIVATE cxx_std_17)
    target_link_libraries(test-jacobi-lookahead PRIVATE llama-common llama ggml-base Threads::Threads)
    add_test(NAME test-jacobi-lookahead COMMAND test-jacobi-lookahead "${CMAKE_BINARY_DIR}/stories15M-q4_0.gguf")
    set_tests_properties(test-jacobi-lookahead PROPERTIES LABELS "main cpu rdna2 speculative" TIMEOUT 300)

    # Hybrid partial-checkpoint restore fidelity (no Jacobi in the probe).
    # Registered on the generated LFM2 hybrid model; the q8_0/FA matrix is run
    # manually against a real hybrid model.
    add_executable(test-hybrid-restore-fidelity rdna2/test-hybrid-restore-fidelity.cpp)
    target_include_directories(test-hybrid-restore-fidelity PRIVATE ../common ../src ../include ../ggml/include ../vendor)
    target_compile_features(test-hybrid-restore-fidelity PRIVATE cxx_std_17)
    target_link_libraries(test-hybrid-restore-fidelity PRIVATE llama-common llama ggml-base Threads::Threads)
    add_test(NAME test-hybrid-restore-fidelity COMMAND test-hybrid-restore-fidelity "${MODEL_DIR}/lfm2-dense.gguf")
    set_tests_properties(test-hybrid-restore-fidelity PROPERTIES FIXTURES_REQUIRED generate-models
        LABELS "model rdna2 speculative" TIMEOUT 300 SKIP_RETURN_CODE 77)

    # SSSD qualification: greedy equivalence, per-token KLD / top-1 agreement and
    # the one-row probe after rejected drafts, through the server's
    # draft/verify/accept/rollback sequence on the generated hybrid model.
    add_executable(test-sssd-qualification rdna2/test-sssd-qualification.cpp)
    target_include_directories(test-sssd-qualification PRIVATE ../common ../src ../include ../ggml/include ../vendor)
    target_compile_features(test-sssd-qualification PRIVATE cxx_std_17)
    target_link_libraries(test-sssd-qualification PRIVATE llama-common llama ggml-base Threads::Threads)
    add_test(NAME test-sssd-qualification COMMAND test-sssd-qualification "${MODEL_DIR}/lfm2-dense.gguf")
    set_tests_properties(test-sssd-qualification PROPERTIES FIXTURES_REQUIRED generate-models
        LABELS "model rdna2 speculative" TIMEOUT 600 SKIP_RETURN_CODE 77)

    # 1112 - block-sparse attention selector (first slice): causal clamp, local
    # window, top-k ties, dedup and KV-row accounting. Pure CPU, no model.
    add_executable(test-block-sparse rdna2/test-block-sparse.cpp)
    target_include_directories(test-block-sparse PRIVATE ../src ../include ../ggml/include)
    target_compile_features(test-block-sparse PRIVATE cxx_std_17)
    target_link_libraries(test-block-sparse PRIVATE llama ggml-base)
    add_test(NAME test-block-sparse COMMAND test-block-sparse)
    set_tests_properties(test-block-sparse PROPERTIES LABELS "main cpu rdna2" TIMEOUT 30)

    # Goose context-matched adjacency drafting (component).
    add_executable(test-goose-adjacency
        rdna2/test-goose-adjacency.cpp
        ../common/goose-adjacency.cpp
        ../common/fly-accept.cpp
        ../tools/server/server-speculative-extensions.cpp)
    target_include_directories(test-goose-adjacency PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-goose-adjacency PRIVATE cxx_std_17)
    target_link_libraries(test-goose-adjacency PRIVATE vendor::hash ggml-base llama-memory-miniz Threads::Threads)
    add_test(NAME test-goose-adjacency COMMAND test-goose-adjacency)
    set_tests_properties(test-goose-adjacency PROPERTIES LABELS "main cpu rdna2 speculative" TIMEOUT 120)

    # KnapSpec decoupled Attention/MLP layer-skip self-speculative decoding + depth calibration.
    add_executable(test-knapspec-draft rdna2/test-knapspec-draft.cpp)
    target_include_directories(test-knapspec-draft PRIVATE ../common ../src ../include ../ggml/include ../vendor)
    target_compile_features(test-knapspec-draft PRIVATE cxx_std_17)
    target_link_libraries(test-knapspec-draft PRIVATE llama-common llama ggml-base Threads::Threads)
    add_test(NAME test-knapspec-draft COMMAND test-knapspec-draft "${CMAKE_BINARY_DIR}/stories15M-q4_0.gguf")
    set_tests_properties(test-knapspec-draft PROPERTIES LABELS "main cpu rdna2 speculative" TIMEOUT 300)

    # 1163 - prompt compiler: zones with budgets, token-exact layout, frozen
    # prefix linter and RAMPART selection as the selector input.
    add_executable(test-prompt-compiler
        rdna2/test-prompt-compiler.cpp
        ../tools/server/server-prompt-compiler.cpp
        ../tools/server/server-rampart.cpp
        ../tools/server/server-agent-safety.cpp
        ../tools/server/server-argument-domain.cpp)
    target_include_directories(test-prompt-compiler PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-prompt-compiler PRIVATE cxx_std_17)
    target_link_libraries(test-prompt-compiler PRIVATE vendor::hash ggml-base llama-common Threads::Threads)
    if (WIN32)
        target_link_libraries(test-prompt-compiler PRIVATE bcrypt)
    endif()
    add_test(NAME test-prompt-compiler COMMAND test-prompt-compiler)
    set_tests_properties(test-prompt-compiler PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 60)

    # 1169 - async approval queue: staged decisions, idempotent submit,
    # non-blocking wait, expiry and single-use approval.
    add_executable(test-approval-queue
        rdna2/test-approval-queue.cpp
        ../tools/server/server-approval-queue.cpp)
    target_include_directories(test-approval-queue PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-approval-queue PRIVATE cxx_std_17)
    target_link_libraries(test-approval-queue PRIVATE Threads::Threads)
    if (WIN32)
        target_link_libraries(test-approval-queue PRIVATE shell32 user32)
    endif()
    add_test(NAME test-approval-queue COMMAND test-approval-queue)
    set_tests_properties(test-approval-queue PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 60)

    # 1150/1151 - hidden-state linear probes, journal training and the bounded
    # out-of-band risk queue.
    add_executable(test-hidden-probes
        rdna2/test-hidden-probes.cpp
        ../tools/server/server-hidden-probes.cpp)
    target_include_directories(test-hidden-probes PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-hidden-probes PRIVATE cxx_std_17)
    add_test(NAME test-hidden-probes COMMAND test-hidden-probes)
    set_tests_properties(test-hidden-probes PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 60)

    # 1207 - duplex interruption: barge-in stops the stream, archives the
    # partial, pauses the scheduler lease and resumes with merged input.
    add_executable(test-duplex-interruption rdna2/test-duplex-interruption.cpp)
    target_include_directories(test-duplex-interruption PRIVATE ${PROJECT_SOURCE_DIR} ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-duplex-interruption PRIVATE cxx_std_17)
    target_link_libraries(test-duplex-interruption PRIVATE server-context vendor::hash)
    add_test(NAME test-duplex-interruption COMMAND test-duplex-interruption)
    set_tests_properties(test-duplex-interruption PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 60)

    # 1158 - signed response receipts covering the identity fields.
    add_executable(test-response-receipts
        rdna2/test-response-receipts.cpp
        ../tools/server/server-agent-safety.cpp
        ../tools/server/server-argument-domain.cpp)
    target_include_directories(test-response-receipts PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-response-receipts PRIVATE cxx_std_17)
    target_link_libraries(test-response-receipts PRIVATE vendor::hash ggml-base llama-common Threads::Threads)
    if (WIN32)
        target_link_libraries(test-response-receipts PRIVATE bcrypt)
    endif()
    add_test(NAME test-response-receipts COMMAND test-response-receipts)
    set_tests_properties(test-response-receipts PROPERTIES LABELS "main cpu rdna2 safety" TIMEOUT 30)

    # 1268 - two-key rule: grant vs independently model-derived proposal.
    add_executable(test-two-key-rule
        rdna2/test-two-key-rule.cpp
        ../tools/server/server-agent-safety.cpp
        ../tools/server/server-argument-domain.cpp)
    target_include_directories(test-two-key-rule PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-two-key-rule PRIVATE cxx_std_17)
    target_link_libraries(test-two-key-rule PRIVATE vendor::hash ggml-base llama-common Threads::Threads)
    if (WIN32)
        target_link_libraries(test-two-key-rule PRIVATE bcrypt)
    endif()
    add_test(NAME test-two-key-rule COMMAND test-two-key-rule)
    set_tests_properties(test-two-key-rule PROPERTIES LABELS "main cpu rdna2 safety" TIMEOUT 30)

    # 1189 - PIVOT trajectory optimization: monotonic acceptance, constraints,
    # structured losses.
    add_executable(test-pivot-refinement
        rdna2/test-pivot-refinement.cpp
        ../tools/server/server-agent-safety.cpp
        ../tools/server/server-argument-domain.cpp)
    target_include_directories(test-pivot-refinement PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-pivot-refinement PRIVATE cxx_std_17)
    target_link_libraries(test-pivot-refinement PRIVATE vendor::hash ggml-base llama-common Threads::Threads)
    if (WIN32)
        target_link_libraries(test-pivot-refinement PRIVATE bcrypt)
    endif()
    add_test(NAME test-pivot-refinement COMMAND test-pivot-refinement)
    set_tests_properties(test-pivot-refinement PROPERTIES LABELS "main cpu rdna2 safety" TIMEOUT 30)

    # 1154 - frozen hash-chained replay: recorded frames, zero model calls.
    add_executable(test-trace-replay
        rdna2/test-trace-replay.cpp
        ../tools/server/server-agent-safety.cpp
        ../tools/server/server-argument-domain.cpp)
    target_include_directories(test-trace-replay PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-trace-replay PRIVATE cxx_std_17)
    target_link_libraries(test-trace-replay PRIVATE vendor::hash ggml-base llama-common Threads::Threads)
    if (WIN32)
        target_link_libraries(test-trace-replay PRIVATE bcrypt)
    endif()
    add_test(NAME test-trace-replay COMMAND test-trace-replay)
    set_tests_properties(test-trace-replay PROPERTIES LABELS "main cpu rdna2 safety" TIMEOUT 30)

    # 1174 - taint tracking primitives used by the tool dispatch gate.
    add_executable(test-taint-tracking
        rdna2/test-taint-tracking.cpp
        ../tools/server/server-memory-intelligence.cpp
        ../tools/server/server-agent-safety.cpp
        ../tools/server/server-argument-domain.cpp)
    target_include_directories(test-taint-tracking PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-taint-tracking PRIVATE cxx_std_17)
    target_link_libraries(test-taint-tracking PRIVATE vendor::hash ggml-base llama-common llama-memory-sqlite Threads::Threads)
    if (WIN32)
        target_link_libraries(test-taint-tracking PRIVATE crypt32)
    endif()
    add_test(NAME test-taint-tracking COMMAND test-taint-tracking)
    set_tests_properties(test-taint-tracking PROPERTIES LABELS "main cpu rdna2 safety" TIMEOUT 60)

    # 1175 - vault byte protection for archive-at-rest.
    add_executable(test-vault-at-rest
        rdna2/test-vault-at-rest.cpp
        ../tools/server/server-memory-intelligence.cpp
        ../tools/server/server-agent-safety.cpp
        ../tools/server/server-argument-domain.cpp)
    target_include_directories(test-vault-at-rest PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-vault-at-rest PRIVATE cxx_std_17)
    target_link_libraries(test-vault-at-rest PRIVATE vendor::hash ggml-base llama-common llama-memory-sqlite Threads::Threads)
    if (WIN32)
        target_link_libraries(test-vault-at-rest PRIVATE crypt32)
    endif()
    add_test(NAME test-vault-at-rest COMMAND test-vault-at-rest)
    set_tests_properties(test-vault-at-rest PROPERTIES LABELS "main cpu rdna2 safety" TIMEOUT 60)

    # 1133 - tool mask plan: the tool_choice:required coverage boundary and the
    # domain-enriched grammar (filesystem trie + live enum).
    add_executable(test-tool-mask-plan
        rdna2/test-tool-mask-plan.cpp
        ../tools/server/server-agent-safety.cpp
        ../tools/server/server-argument-domain.cpp)
    target_include_directories(test-tool-mask-plan PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
    target_compile_features(test-tool-mask-plan PRIVATE cxx_std_17)
    target_link_libraries(test-tool-mask-plan PRIVATE vendor::hash ggml-base llama-common Threads::Threads)
    if (WIN32)
        target_link_libraries(test-tool-mask-plan PRIVATE bcrypt)
    endif()
    add_test(NAME test-tool-mask-plan COMMAND test-tool-mask-plan)
    set_tests_properties(test-tool-mask-plan PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 60)

    if (WIN32 AND Python3_Interpreter_FOUND)
        add_executable(test-mcp-safety-dispatch rdna2/test-mcp-safety-dispatch.cpp)
        target_include_directories(test-mcp-safety-dispatch PRIVATE ../common ../src ../include ../tools/server ../ggml/include ../vendor)
        target_compile_features(test-mcp-safety-dispatch PRIVATE cxx_std_17)
        target_link_libraries(test-mcp-safety-dispatch PRIVATE server-context)
        target_compile_definitions(test-mcp-safety-dispatch PRIVATE
            LLAMA_TEST_PYTHON_EXECUTABLE="${LLAMA_TEST_PYTHON_EXECUTABLE_PATH}"
            LLAMA_TEST_MCP_FIXTURE="${PROJECT_SOURCE_DIR}/tools/server/tests/fixtures/mcp_echo_server.py"
            LLAMA_TEST_MCP_LARGE_OUTPUT_FIXTURE="${PROJECT_SOURCE_DIR}/tools/server/tests/fixtures/mcp_large_output_server.py"
            LLAMA_TEST_MCP_HTTP_FIXTURE="${PROJECT_SOURCE_DIR}/tools/server/tests/fixtures/mcp_http_echo_server.py")
        add_test(NAME test-mcp-safety-dispatch COMMAND test-mcp-safety-dispatch)
        set_tests_properties(test-mcp-safety-dispatch PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
            LABELS "main cpu rdna2 safety mcp integration" TIMEOUT 60)
    endif()
endif()



# Recovered Argus inference and workflow regression tests.
foreach (test_name IN ITEMS test-argus-inference test-argus-workflow test-argus-native)
    add_executable(${test_name} rdna2/${test_name}.cpp)
    target_include_directories(${test_name} PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/vendor)
    target_compile_features(${test_name} PRIVATE cxx_std_17)
    target_link_libraries(${test_name} PRIVATE server-context Threads::Threads)
    if (test_name STREQUAL "test-argus-workflow" OR test_name STREQUAL "test-argus-native")
        add_test(NAME ${test_name} COMMAND ${test_name} "${CMAKE_CURRENT_BINARY_DIR}/${test_name}-data")
    else()
        add_test(NAME ${test_name} COMMAND ${test_name})
    endif()
    set_tests_properties(${test_name} PROPERTIES LABELS "main cpu rdna2 runtime" TIMEOUT 120)
endforeach()
