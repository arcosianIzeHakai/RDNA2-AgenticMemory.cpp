# SPDX-License-Identifier: MIT
# Copyright (c) 2026 RDNA2-AgenticMemory.cpp contributors
# Builds rdna2-audio-worker.exe against audiocpp.dll; see AUDIO-LICENSES.md for combined-work terms.
cmake_minimum_required(VERSION 3.24)
project(rdna2-audio-worker LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED AUDIOCPP_SOURCE_DIR OR NOT EXISTS "${AUDIOCPP_SOURCE_DIR}/include/audiocpp.h")
    message(FATAL_ERROR "Set AUDIOCPP_SOURCE_DIR to the pinned audio.cpp checkout")
endif()
if(NOT DEFINED AUDIOCPP_LIB OR NOT EXISTS "${AUDIOCPP_LIB}")
    message(FATAL_ERROR "Set AUDIOCPP_LIB to the built audiocpp.lib import library")
endif()
if(NOT DEFINED JSON_INCLUDE_DIR OR NOT EXISTS "${JSON_INCLUDE_DIR}/json.hpp")
    message(FATAL_ERROR "Set JSON_INCLUDE_DIR to the directory containing json.hpp")
endif()

find_package(hip REQUIRED CONFIG)

add_executable(rdna2-audio-worker worker.cpp)
target_include_directories(rdna2-audio-worker PRIVATE
    "${AUDIOCPP_SOURCE_DIR}/include"
    "${JSON_INCLUDE_DIR}"
)
target_compile_definitions(rdna2-audio-worker PRIVATE AUDIOCPP_USE_DLL)
target_link_libraries(rdna2-audio-worker PRIVATE "${AUDIOCPP_LIB}" hip::host advapi32 psapi)
if(MSVC)
    target_compile_options(rdna2-audio-worker PRIVATE /utf-8 /EHsc)
endif()
