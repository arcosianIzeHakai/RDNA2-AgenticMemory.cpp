llama_add_compile_flags()

#
# libraries
#

# llama

file(GLOB LLAMA_MODELS_SOURCES "models/*.cpp")

set(LLAMA_CORE_SOURCES
    llama.cpp
    llama-adapter.cpp
    llama-arch.cpp
    llama-batch.cpp
    llama-chat.cpp
    llama-context.cpp
    llama-cparams.cpp
    llama-grammar.cpp
    llama-graph.cpp
    llama-hparams.cpp
    llama-impl.cpp
    llama-io.cpp
    llama-storage.cpp
    llama-storage-stream.cpp
    llama-storage-chain.cpp
    llama-storage-status.cpp
    llama-storage-integrity.cpp
    llama-storage-standalone.cpp
    llama-storage-file.cpp
    llama-kvarn.cpp
    llama-xkv.cpp
    llama-kv-prism.cpp
    llama-kv-hvkv.cpp
    llama-kv-merge.cpp
    llama-kv-bitdecoding.cpp
    llama-kv-h1b.cpp
    llama-kv-cache-tail.cpp
    llama-kv-tail-request.cpp
    llama-kv-cache-placement.cpp
    llama-kv-cache-kvarn.cpp
    llama-kv-cache.cpp
    llama-kv-cache-iswa.cpp
    llama-kv-cache-dsa.cpp
    llama-kv-cache-dsa-iswa.cpp
    llama-kv-cache-msa.cpp
    llama-kv-cache-dsv4.cpp
    llama-memory.cpp
    llama-block-sparse.cpp
    llama-beacon-kv.cpp
    llama-kv-eviction.cpp
    llama-kv-codecs.cpp
    llama-palquant.cpp
    llama-moe-cache.cpp
    llama-moe-router.cpp
    moe-router-delta.cpp
    llama-memory-hybrid.cpp
    llama-memory-hybrid-iswa.cpp
    llama-memory-hybrid-idx.cpp
    llama-memory-recurrent.cpp
    llama-mmap.cpp
    llama-model-loader.cpp
    llama-model-saver.cpp
    llama-model.cpp
    llama-quant.cpp
    llama-sampler.cpp
    llama-vocab.cpp
    unicode-data.cpp
    unicode.cpp
)

# Object linkage keeps the offline optimizer inside installed libllama archives,
# rather than introducing an uninstalled private static-library dependency.
add_library(llama-sinq-optimizer OBJECT llama-sinq.cpp llama-sinq-activation.cpp
    sinq/sinq-awq.cpp sinq/sinq-local-score.cpp sinq/sinq-candidates.cpp sinq/sinq-native-codec.cpp
    sinq/sinq-parameters.cpp
    ../vendor/hash/sha256/sha256.c)
set_target_properties(llama-sinq-optimizer PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(llama-sinq-optimizer PRIVATE cxx_std_17)
target_include_directories(llama-sinq-optimizer PRIVATE . ../vendor/hash ../vendor/nlohmann)
target_link_libraries(llama-sinq-optimizer PUBLIC ggml)
if (WIN32)
    target_link_libraries(llama-sinq-optimizer PUBLIC bcrypt)
endif()

add_library(llama
            ../include/llama.h
            ${LLAMA_CORE_SOURCES}
            unicode.h
            ${LLAMA_MODELS_SOURCES}
            )

set_target_properties(llama PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION ${LLAMA_VERSION_MAJOR}
    MACHO_CURRENT_VERSION 0 # keep macOS linker from seeing oversized version number
    UNITY_BUILD ON
    UNITY_BUILD_BATCH_SIZE 16
)

# exclude non-model sources from unity build
set_source_files_properties(${LLAMA_CORE_SOURCES} ../include/llama.h unicode.h
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)

configure_file(llama-version.h.in ${CMAKE_CURRENT_BINARY_DIR}/llama-version.h @ONLY)

target_include_directories(llama PRIVATE . ${CMAKE_CURRENT_BINARY_DIR} ../vendor ../vendor/hash ../vendor/nlohmann)
target_include_directories(llama PUBLIC ../include)
target_compile_features   (llama PRIVATE cxx_std_17) # don't bump

find_package(Threads REQUIRED)
target_link_libraries(llama PUBLIC ggml PRIVATE llama-sinq-optimizer llama-memory-miniz Threads::Threads)
if (WIN32)
    target_link_libraries(llama PRIVATE bcrypt psapi)
endif()

if (BUILD_SHARED_LIBS)
    set_target_properties(llama PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama PUBLIC  LLAMA_SHARED)
endif()

