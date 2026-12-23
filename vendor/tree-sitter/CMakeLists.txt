# Vendored tree-sitter runtime (MIT, tree-sitter/tree-sitter v0.24.7) with the
# tree-sitter-python (MIT, v0.23.6), tree-sitter-c (MIT, v0.23.4),
# tree-sitter-cpp (MIT, v0.23.4), tree-sitter-rust (MIT, v0.23.2),
# tree-sitter-typescript (MIT, v0.23.2; typescript and tsx grammars),
# tree-sitter-javascript (MIT, v0.23.1), tree-sitter-go (MIT, v0.23.4) and
# tree-sitter-powershell (MIT, v0.25.9) grammars. The Markdown pair
# (tree-sitter-markdown block and tree-sitter-markdown-inline, MIT) and
# tree-sitter-cmake (MIT) come from their upstream sources at ABI 14.
# Used by the code-intelligence workspace index for real AST parsing instead
# of line heuristics.

set(TARGET vendor-tree-sitter)

add_library(${TARGET} STATIC
    src/lib.c
    ../tree-sitter-python/src/parser.c
    ../tree-sitter-python/src/scanner.c
    ../tree-sitter-c/src/parser.c
    ../tree-sitter-cpp/src/parser.c
    ../tree-sitter-cpp/src/scanner.c
    ../tree-sitter-rust/src/parser.c
    ../tree-sitter-rust/src/scanner.c
    ../tree-sitter-typescript/typescript/src/parser.c
    ../tree-sitter-typescript/typescript/src/scanner.c
    ../tree-sitter-typescript/tsx/src/parser.c
    ../tree-sitter-typescript/tsx/src/scanner.c
    ../tree-sitter-javascript/src/parser.c
    ../tree-sitter-javascript/src/scanner.c
    ../tree-sitter-go/src/parser.c
    ../tree-sitter-powershell/src/parser.c
    ../tree-sitter-powershell/src/scanner.c
    ../tree-sitter-markdown/src/parser.c
    ../tree-sitter-markdown/src/scanner.c
    ../tree-sitter-markdown-inline/src/parser.c
    ../tree-sitter-markdown-inline/src/scanner.c
    ../tree-sitter-cmake/src/parser.c
    ../tree-sitter-cmake/src/scanner.c
)

add_library(vendor::tree-sitter ALIAS ${TARGET})

# The runtime's amalgamation includes the rest of lib/src relative to itself.
target_include_directories(${TARGET} PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../tree-sitter-python/src
    ${CMAKE_CURRENT_SOURCE_DIR}/../tree-sitter-c/src
    ${CMAKE_CURRENT_SOURCE_DIR}/../tree-sitter-cpp/src
    ${CMAKE_CURRENT_SOURCE_DIR}/../tree-sitter-rust/src
    ${CMAKE_CURRENT_SOURCE_DIR}/../tree-sitter-typescript/typescript/src
    ${CMAKE_CURRENT_SOURCE_DIR}/../tree-sitter-typescript/tsx/src
    ${CMAKE_CURRENT_SOURCE_DIR}/../tree-sitter-javascript/src
    ${CMAKE_CURRENT_SOURCE_DIR}/../tree-sitter-go/src
    ${CMAKE_CURRENT_SOURCE_DIR}/../tree-sitter-powershell/src
    ${CMAKE_CURRENT_SOURCE_DIR}/../tree-sitter-markdown/src
    ${CMAKE_CURRENT_SOURCE_DIR}/../tree-sitter-markdown-inline/src
    ${CMAKE_CURRENT_SOURCE_DIR}/../tree-sitter-cmake/src
)
target_include_directories(${TARGET} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

set_target_properties(${TARGET} PROPERTIES POSITION_INDEPENDENT_CODE ON)

# Generated grammar code is not warning clean; keep warnings for our own code.
if (CMAKE_C_COMPILER_ID STREQUAL "MSVC")
    set(NO_WARN_FLAG /w)
else()
    set(NO_WARN_FLAG -w)
endif()
set_source_files_properties(
    src/lib.c
    ../tree-sitter-python/src/parser.c
    ../tree-sitter-python/src/scanner.c
    ../tree-sitter-c/src/parser.c
    ../tree-sitter-cpp/src/parser.c
    ../tree-sitter-cpp/src/scanner.c
    ../tree-sitter-rust/src/parser.c
    ../tree-sitter-rust/src/scanner.c
    ../tree-sitter-typescript/typescript/src/parser.c
    ../tree-sitter-typescript/typescript/src/scanner.c
    ../tree-sitter-typescript/tsx/src/parser.c
    ../tree-sitter-typescript/tsx/src/scanner.c
    ../tree-sitter-javascript/src/parser.c
    ../tree-sitter-javascript/src/scanner.c
    ../tree-sitter-go/src/parser.c
    ../tree-sitter-powershell/src/parser.c
    ../tree-sitter-powershell/src/scanner.c
    ../tree-sitter-markdown/src/parser.c
    ../tree-sitter-markdown/src/scanner.c
    ../tree-sitter-markdown-inline/src/parser.c
    ../tree-sitter-markdown-inline/src/scanner.c
    ../tree-sitter-cmake/src/parser.c
    ../tree-sitter-cmake/src/scanner.c
    PROPERTIES COMPILE_OPTIONS ${NO_WARN_FLAG})
