# CPU reference forward of Inkling 2 Mini (src/ref/), its tool and tests.
# Works both from the top-level build (add_subdirectory(src/ref)) and as a standalone project:
#   cmake -S src/ref -B build-ref -G Ninja -DCMAKE_CXX_COMPILER=/usr/lib/llvm-21/bin/clang++
cmake_minimum_required(VERSION 3.21)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
  endif()
  project(twostroke_ref LANGUAGES CXX)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  find_package(Threads REQUIRED)
  set(TS_REF_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../..)
  add_library(twostroke_core STATIC
    ${TS_REF_ROOT}/src/core/status.cpp ${TS_REF_ROOT}/src/core/log.cpp ${TS_REF_ROOT}/src/core/arena.cpp
    ${TS_REF_ROOT}/src/core/thread_pool.cpp ${TS_REF_ROOT}/src/core/env.cpp)
  target_include_directories(twostroke_core PUBLIC ${TS_REF_ROOT}/src)
  target_link_libraries(twostroke_core PUBLIC Threads::Threads)
  enable_testing()
  add_custom_target(tests)
else()
  set(TS_REF_ROOT ${PROJECT_SOURCE_DIR})
endif()

# The reference is numerics-sensitive: no -ffast-math (it would break the reference's rounding points and
# the divide-versus-reciprocal rules). -march=native only for this library and its tools.
option(TWOSTROKE_REF_NATIVE "Build the CPU reference with -march=native" ON)

add_library(twostroke_ref STATIC
  ${TS_REF_ROOT}/src/ref/parallel.cpp
  ${TS_REF_ROOT}/src/ref/gemm.cpp
  ${TS_REF_ROOT}/src/ref/io.cpp
  ${TS_REF_ROOT}/src/ref/compare.cpp
  ${TS_REF_ROOT}/src/ref/model.cpp)
target_link_libraries(twostroke_ref PUBLIC twostroke_core)
target_compile_options(twostroke_ref PRIVATE -O3 -fno-fast-math -ffp-contract=off
                       $<$<BOOL:${TWOSTROKE_REF_NATIVE}>:-march=native>)
# Matmul and dot-product accumulation order is backend-defined, so the kernels may use
# FMA; everything else keeps separate multiply and add roundings.
set_source_files_properties(${TS_REF_ROOT}/src/ref/gemm.cpp PROPERTIES COMPILE_OPTIONS -ffp-contract=fast)

if(TWOSTROKE_BUILD_DEV_TOOLS)
  add_executable(ref_forward ${TS_REF_ROOT}/tools/ref_forward/main.cpp)
  target_link_libraries(ref_forward PRIVATE twostroke_ref)
endif()

# Unit tests (no model needed) plus golden smoke tests that SKIP when the model or the golden data
# are absent (TWOSTROKE_MODEL_DIR, TWOSTROKE_GOLDEN_DIR). The full golden cases are not ctest
# entries: run tools/ref_forward (minutes to tens of minutes on CPU).
add_executable(twostroke_tests_ref ${TS_REF_ROOT}/tests/test_main.cpp ${TS_REF_ROOT}/tests/ref/test_ref.cpp)
target_link_libraries(twostroke_tests_ref PRIVATE twostroke_ref)
target_compile_options(twostroke_tests_ref PRIVATE -ffp-contract=off)
add_dependencies(tests twostroke_tests_ref)
add_test(NAME ref COMMAND twostroke_tests_ref)
set_tests_properties(ref PROPERTIES LABELS host)

# CPU reference of the plain Qwen3 family and its tests (top-level build only: it reads the weights with
# src/weights). The golden tests SKIP without TWOSTROKE_QWEN3_MODEL_DIR and TWOSTROKE_QWEN3_GOLDEN_DIR.
if(NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  add_library(twostroke_ref_qwen3 STATIC qwen3.cpp)
  target_link_libraries(twostroke_ref_qwen3 PUBLIC twostroke_ref twostroke_weights)
  target_compile_options(twostroke_ref_qwen3 PRIVATE -O3 -fno-fast-math -ffp-contract=off
                         $<$<BOOL:${TWOSTROKE_REF_NATIVE}>:-march=native>)
  add_executable(twostroke_tests_qwen3_ref ${TS_REF_ROOT}/tests/test_main.cpp ${TS_REF_ROOT}/tests/ref/test_qwen3_ref.cpp)
  target_link_libraries(twostroke_tests_qwen3_ref PRIVATE twostroke_ref_qwen3)
  target_compile_options(twostroke_tests_qwen3_ref PRIVATE -O2 -ffp-contract=off)
  add_dependencies(tests twostroke_tests_qwen3_ref)
  add_test(NAME qwen3_ref COMMAND twostroke_tests_qwen3_ref)
  set_tests_properties(qwen3_ref PROPERTIES LABELS host)
endif()
