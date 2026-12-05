cmake_minimum_required(VERSION 3.24)   # 3.24+ needed for CMAKE_CUDA_ARCHITECTURES=native

project(inferLLM
    VERSION 0.1.0
    DESCRIPTION "C++/CUDA LLM inference runtime"
    LANGUAGES C CXX CUDA)

# ----------------------------------------------------------------------------
# Options
# ----------------------------------------------------------------------------
option(INFERLLM_BUILD_TESTS      "Build unit and golden tests"        ON)
option(INFERLLM_BUILD_BENCHMARKS "Build benchmark executables"        ON)
option(INFERLLM_BUILD_TOOLS      "Build CLI tools"                    ON)
option(INFERLLM_ENABLE_NVTX      "Emit NVTX ranges for Nsight"        ON)
set(INFERLLM_CUDA_ARCHITECTURES "native" CACHE STRING
    "CUDA SM architectures, e.g. 86;89;90 or 'native'")

# ----------------------------------------------------------------------------
# Defaults
# ----------------------------------------------------------------------------
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)   # for clangd / IDEs
set(CMAKE_CUDA_ARCHITECTURES ${INFERLLM_CUDA_ARCHITECTURES})

find_package(CUDAToolkit REQUIRED)      # provides CUDA::cudart, CUDA::cublas, CUDA::cublasLt

# ----------------------------------------------------------------------------
# Core library: host C++ + CUDA kernels
# ----------------------------------------------------------------------------
file(GLOB_RECURSE INFERLLM_CXX_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp)
file(GLOB_RECURSE INFERLLM_CUDA_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/kernels/*.cu)

add_library(inferllm STATIC ${INFERLLM_CXX_SOURCES} ${INFERLLM_CUDA_SOURCES})
add_library(inferLLM::inferllm ALIAS inferllm)

target_include_directories(inferllm
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)


target_link_libraries(inferllm
    PUBLIC
        CUDA::cudart
        CUDA::cublas
        CUDA::cublasLt)

target_compile_options(inferllm PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU,Clang>>:-Wall -Wextra -Wpedantic>
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -lineinfo>)

# NVTX ranges show up in Nsight Systems timelines
if(INFERLLM_ENABLE_NVTX AND TARGET CUDA::nvtx3)
    target_link_libraries(inferllm PUBLIC CUDA::nvtx3)
    target_compile_definitions(inferllm PUBLIC INFERLLM_ENABLE_NVTX=1)
endif()

# ----------------------------------------------------------------------------
# Helper: one executable per source file in a directory
# ----------------------------------------------------------------------------
function(inferllm_add_programs GLOB_PATTERN)
    file(GLOB sources CONFIGURE_DEPENDS ${GLOB_PATTERN})
    foreach(src IN LISTS sources)
        get_filename_component(name ${src} NAME_WE)
        add_executable(${name} ${src})
        target_link_libraries(${name} PRIVATE inferllm)
        set_target_properties(${name} PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/${ARG_SUBDIR})
    endforeach()
endfunction()

# ----------------------------------------------------------------------------
# CLI tools
# ----------------------------------------------------------------------------
if(INFERLLM_BUILD_TOOLS)
    file(GLOB INFERLLM_TOOL_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tools/*.cpp)
    foreach(src IN LISTS INFERLLM_TOOL_SOURCES)
        get_filename_component(name ${src} NAME_WE)
        add_executable(${name} ${src})
        target_link_libraries(${name} PRIVATE inferllm)
    endforeach()
endif()

# ----------------------------------------------------------------------------
# Benchmarks
# ----------------------------------------------------------------------------
if(INFERLLM_BUILD_BENCHMARKS)
    file(GLOB INFERLLM_BENCH_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/*.cpp)
    foreach(src IN LISTS INFERLLM_BENCH_SOURCES)
        get_filename_component(name ${src} NAME_WE)
        add_executable(${name} ${src})
        target_link_libraries(${name} PRIVATE inferllm)
    endforeach()
endif()

# ----------------------------------------------------------------------------
# Tests (GoogleTest)
# ----------------------------------------------------------------------------
if(INFERLLM_BUILD_TESTS)
    include(FetchContent)
    FetchContent_Declare(googletest
        URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.zip
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)

    enable_testing()
    include(GoogleTest)

    file(GLOB INFERLLM_TEST_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/*_test.cpp)
    foreach(src IN LISTS INFERLLM_TEST_SOURCES)
        get_filename_component(name ${src} NAME_WE)
        add_executable(${name} ${src})
        target_link_libraries(${name} PRIVATE inferllm GTest::gtest_main)
        gtest_discover_tests(${name})
    endforeach()
endif()

# ----------------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------------
message(STATUS "inferLLM ${PROJECT_VERSION}")
message(STATUS "  CUDA architectures : ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "  Build type         : ${CMAKE_BUILD_TYPE}")
message(STATUS "  NVTX               : ${INFERLLM_ENABLE_NVTX}")
message(STATUS "  Tests / Bench / CLI: ${INFERLLM_BUILD_TESTS} / ${INFERLLM_BUILD_BENCHMARKS} / ${INFERLLM_BUILD_TOOLS}")