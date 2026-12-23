# mtmd needs these even when common is not built
add_subdirectory(hash)
add_subdirectory(miniaudio)
add_subdirectory(nlohmann)
add_subdirectory(sheredom)
add_subdirectory(stb)

# Deflate support for the core storage chain's versioned block compression;
# not limited to server builds. Miniz is limited to Deflate support (no ZIP or
# stdio APIs).
add_library(llama-memory-miniz STATIC
    miniz/miniz.c
    miniz/miniz_tdef.c
    miniz/miniz_tinfl.c
)
target_include_directories(llama-memory-miniz PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/miniz)
target_compile_definitions(llama-memory-miniz PRIVATE
    MINIZ_NO_ARCHIVE_APIS
    MINIZ_NO_STDIO
    MINIZ_NO_TIME
)
set_target_properties(llama-memory-miniz PROPERTIES POSITION_INDEPENDENT_CODE ON)

if (LLAMA_BUILD_SERVER)
    # Local append-only conversation archive dependencies. SQLite is built
    # with FTS5.
    add_library(llama-memory-sqlite STATIC sqlite/sqlite3.c)
    target_include_directories(llama-memory-sqlite PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/sqlite)
    target_compile_definitions(llama-memory-sqlite PRIVATE
        SQLITE_ENABLE_FTS5
        SQLITE_THREADSAFE=1
        SQLITE_OMIT_LOAD_EXTENSION
        SQLITE_DEFAULT_FOREIGN_KEYS=1
    )
    set_target_properties(llama-memory-sqlite PROPERTIES POSITION_INDEPENDENT_CODE ON)

    # Real AST parsing for the code-intelligence index (tree-sitter + Python).
    add_subdirectory(tree-sitter)
endif()

# only used by common
if (LLAMA_BUILD_COMMON)
    add_subdirectory(cpp-httplib)
endif()
