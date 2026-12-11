# Weights: safetensors reader, the .2sw weight file, the Inkling 2 Mini converter (tools/convert),
# the device loader, and their tests (tests/weights).
# Works from the top-level build (add_subdirectory(src/weights), after src/kernels/dense) and as a
# standalone project:
#   cmake -S src/weights -B build-weights -G Ninja -DCMAKE_CXX_COMPILER=/usr/lib/llvm-21/bin/clang++
cmake_minimum_required(VERSION 3.21)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
  endif()
  project(twostroke_weights LANGUAGES CXX)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  find_package(Threads REQUIRED)
  set(TS_W_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../..)
  option(TWOSTROKE_ENABLE_HIP "Build the device loader and its GPU test" ON)
  if(TWOSTROKE_ENABLE_HIP)
    find_package(hip CONFIG QUIET)
    if(NOT hip_FOUND)
      message(STATUS "weights: HIP not found, building host parts only")
      set(TWOSTROKE_ENABLE_HIP OFF)
    endif()
  endif()
  add_library(twostroke_options INTERFACE)
  target_include_directories(twostroke_options INTERFACE ${TS_W_ROOT}/src)
  target_compile_options(twostroke_options INTERFACE -Wall -Wextra)
  if(TWOSTROKE_ENABLE_HIP)
    target_compile_definitions(twostroke_options INTERFACE TWOSTROKE_HAVE_HIP=1)
  endif()
  add_library(twostroke_core STATIC
    ${TS_W_ROOT}/src/core/status.cpp ${TS_W_ROOT}/src/core/log.cpp ${TS_W_ROOT}/src/core/arena.cpp
    ${TS_W_ROOT}/src/core/thread_pool.cpp ${TS_W_ROOT}/src/core/env.cpp
    ${TS_W_ROOT}/src/core/sha256.cpp)
  target_link_libraries(twostroke_core PUBLIC twostroke_options Threads::Threads)
  add_library(twostroke_dense_host STATIC ${TS_W_ROOT}/src/kernels/dense/dense_format.cpp)
  target_link_libraries(twostroke_dense_host PUBLIC twostroke_core)
  add_library(twostroke_backend STATIC ${TS_W_ROOT}/src/backend/backend.cpp)
  target_link_libraries(twostroke_backend PUBLIC twostroke_core)
  if(TWOSTROKE_ENABLE_HIP)
    target_sources(twostroke_backend PRIVATE ${TS_W_ROOT}/src/backend/hip/hip_backend.cpp)
    string(REPLACE ";" "," TS_HIP_ARCHS "${CMAKE_HIP_ARCHITECTURES}")
    set_property(SOURCE ${TS_W_ROOT}/src/backend/hip/hip_backend.cpp APPEND PROPERTY COMPILE_DEFINITIONS
                 "TWOSTROKE_HIP_ARCHS=\"${TS_HIP_ARCHS}\"")
    target_link_libraries(twostroke_backend PUBLIC hip::host)
  endif()
  enable_testing()
  add_custom_target(tests)
else()
  set(TS_W_ROOT ${PROJECT_SOURCE_DIR})
endif()

# Host part. The safetensors header is parsed with the server's strict JSON module (server/json.h,
# host-only, no other server dependency), compiled in here rather than linking the server library.
add_library(twostroke_weights STATIC
  ${TS_W_ROOT}/src/weights/format.cpp
  ${TS_W_ROOT}/src/weights/safetensors.cpp
  ${TS_W_ROOT}/src/weights/file.cpp
  ${TS_W_ROOT}/src/weights/inkling.cpp
  ${TS_W_ROOT}/src/weights/convert.cpp
  ${TS_W_ROOT}/src/weights/drafter_convert.cpp
  ${TS_W_ROOT}/src/weights/hf_folder.cpp
  ${TS_W_ROOT}/src/weights/hf_detect.cpp
  ${TS_W_ROOT}/src/weights/tensor_plan.cpp
  ${TS_W_ROOT}/src/weights/sw2.cpp
  ${TS_W_ROOT}/src/weights/pack.cpp
  ${TS_W_ROOT}/src/weights/model_store.cpp
  ${TS_W_ROOT}/src/server/json.cpp)
target_link_libraries(twostroke_weights PUBLIC twostroke_dense_host twostroke_core)

# Each public header compiles on its own (top-level build only).
if(TARGET twostroke_header_check)
  foreach(h weights/format.h weights/safetensors.h weights/file.h weights/inkling.h weights/convert.h weights/loader.h
          weights/hf_folder.h weights/hf_detect.h weights/tensor_plan.h weights/model_source.h weights/sw2.h weights/pack.h
          weights/model_store.h)
    string(REPLACE "/" "_" stem ${h})
    set(tu ${CMAKE_BINARY_DIR}/header_check/${stem}.cpp)
    file(WRITE ${tu}.in "#include \"${h}\"\n#include \"${h}\"  // include guard check\n")
    configure_file(${tu}.in ${tu} COPYONLY)
    target_sources(twostroke_header_check PRIVATE ${tu})
  endforeach()
endif()

if(TWOSTROKE_BUILD_DEV_TOOLS)
  add_executable(2stroke-convert ${TS_W_ROOT}/tools/convert/main.cpp)
  target_link_libraries(2stroke-convert PRIVATE twostroke_weights)
  add_executable(2stroke-convert-drafter ${TS_W_ROOT}/tools/convert/drafter_main.cpp)
  target_link_libraries(2stroke-convert-drafter PRIVATE twostroke_weights)
endif()

add_executable(2stroke-quantize-nvfp4 EXCLUDE_FROM_ALL ${TS_W_ROOT}/tools/quantize-nvfp4/main.cpp)
target_link_libraries(2stroke-quantize-nvfp4 PRIVATE twostroke_weights twostroke_blocks_matrix)

# Host-only fallback when the unified GPU binary is not built.
if(NOT ((TWOSTROKE_ENABLE_GPU OR TWOSTROKE_ENABLE_METAL) AND ICU_FOUND))
  add_executable(2stroke ${TS_W_ROOT}/src/cli/main.cpp)
  target_link_libraries(2stroke PRIVATE twostroke_weights twostroke_server)
  set_target_properties(2stroke PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
  install(TARGETS 2stroke RUNTIME DESTINATION bin)
endif()

# Host tests: format, reader hardening, converter helpers; plus checkpoint tests that SKIP unless
# TWOSTROKE_MODEL_DIR (a path) and TWOSTROKE_2SW (a path
# to the .2sw file) exist. The expert oracle uses the CPU reference's scalar
# formats (src/ref/numeric.h, header-only), not the converter's code.
add_executable(twostroke_tests_weights
  ${TS_W_ROOT}/tests/test_main.cpp
  ${TS_W_ROOT}/tests/weights/test_weights.cpp
  ${TS_W_ROOT}/tests/weights/test_weights_model.cpp)
target_link_libraries(twostroke_tests_weights PRIVATE twostroke_weights)
add_dependencies(tests twostroke_tests_weights)
add_test(NAME weights COMMAND twostroke_tests_weights)
set_tests_properties(weights PROPERTIES LABELS host)

# The Hugging Face folder reader. One test SKIPs unless TWOSTROKE_QWEN06_DIR names a Qwen3-0.6B folder.
add_executable(twostroke_tests_hf
  ${TS_W_ROOT}/tests/test_main.cpp
  ${TS_W_ROOT}/tests/weights/test_hf_folder.cpp
  ${TS_W_ROOT}/tests/weights/test_nvfp4_expand.cpp)
target_compile_definitions(twostroke_tests_hf PRIVATE TWOSTROKE_NVFP4_FIXTURES="${TS_W_ROOT}/tests/data/nvfp4")
target_link_libraries(twostroke_tests_hf PRIVATE twostroke_weights twostroke_blocks_matrix)
add_dependencies(tests twostroke_tests_hf)
add_test(NAME weights_hf COMMAND twostroke_tests_hf)
set_tests_properties(weights_hf PROPERTIES LABELS host)

# The .2sw version 2 file, pack and the model commands. One test SKIPs unless TWOSTROKE_QWEN06_DIR names a Qwen3-0.6B folder.
add_executable(twostroke_tests_sw2
  ${TS_W_ROOT}/tests/test_main.cpp
  ${TS_W_ROOT}/tests/weights/test_sw2.cpp
  ${TS_W_ROOT}/tests/weights/test_sw2_more.cpp
  ${TS_W_ROOT}/tests/weights/test_model_store.cpp)
target_include_directories(twostroke_tests_sw2 PRIVATE ${TS_W_ROOT}/tests)
target_link_libraries(twostroke_tests_sw2 PRIVATE twostroke_weights)
add_dependencies(tests twostroke_tests_sw2)
add_test(NAME weights_sw2 COMMAND twostroke_tests_sw2)
set_tests_properties(weights_sw2 PROPERTIES LABELS host)

# Fuzzing the folder reader and the .2sw reader. TWOSTROKE_FUZZ: libFuzzer (clang). TWOSTROKE_FUZZ_STANDALONE: our own driver
# (fuzz/standalone_main.cpp), for compilers without libFuzzer. Use both with ASan and UBSan.
option(TWOSTROKE_FUZZ_STANDALONE "Build fuzz_hf with our own driver (GCC; use with ASan/UBSan)" OFF)
set(TS_HF_FUZZ_SOURCES
  ${TS_W_ROOT}/src/weights/hf_folder.cpp ${TS_W_ROOT}/src/weights/hf_detect.cpp ${TS_W_ROOT}/src/weights/tensor_plan.cpp
  ${TS_W_ROOT}/src/weights/safetensors.cpp ${TS_W_ROOT}/src/weights/sw2.cpp ${TS_W_ROOT}/src/weights/format.cpp
  ${TS_W_ROOT}/src/weights/file.cpp
  ${TS_W_ROOT}/src/server/json.cpp)
foreach(target hf sw2)
  if(TWOSTROKE_FUZZ)
    add_executable(fuzz_${target} ${TS_W_ROOT}/fuzz/fuzz_${target}.cpp ${TS_HF_FUZZ_SOURCES})
    target_include_directories(fuzz_${target} PRIVATE ${TS_W_ROOT}/tests)
    target_compile_options(fuzz_${target} PRIVATE -fsanitize=fuzzer)
    target_link_options(fuzz_${target} PRIVATE -fsanitize=fuzzer)
    target_link_libraries(fuzz_${target} PRIVATE twostroke_core)
  elseif(TWOSTROKE_FUZZ_STANDALONE)
    # The driver defines the coverage hook, so it and the target are not instrumented themselves.
    add_library(fuzz_${target}_code OBJECT ${TS_HF_FUZZ_SOURCES})
    target_compile_options(fuzz_${target}_code PRIVATE -fsanitize-coverage=trace-pc)
    target_link_libraries(fuzz_${target}_code PUBLIC twostroke_core)
    add_executable(fuzz_${target} ${TS_W_ROOT}/fuzz/fuzz_${target}.cpp ${TS_W_ROOT}/fuzz/standalone_main.cpp)
    target_include_directories(fuzz_${target} PRIVATE ${TS_W_ROOT}/tests)
    target_link_libraries(fuzz_${target} PRIVATE fuzz_${target}_code)
  endif()
endforeach()
# The .2sw reader is also replayed on every test run.
add_executable(twostroke_fuzz_sw2_replay ${TS_W_ROOT}/fuzz/fuzz_sw2.cpp ${TS_W_ROOT}/fuzz/replay_main.cpp)
target_include_directories(twostroke_fuzz_sw2_replay PRIVATE ${TS_W_ROOT}/tests)
target_link_libraries(twostroke_fuzz_sw2_replay PRIVATE twostroke_weights)
add_dependencies(tests twostroke_fuzz_sw2_replay)
add_test(NAME fuzz_sw2_replay COMMAND twostroke_fuzz_sw2_replay 20000 1 ${TS_W_ROOT}/fuzz/corpus/sw2)
set_tests_properties(fuzz_sw2_replay PROPERTIES LABELS host)

add_executable(twostroke_fuzz_hf_replay ${TS_W_ROOT}/fuzz/fuzz_hf.cpp ${TS_W_ROOT}/fuzz/replay_main.cpp)
target_include_directories(twostroke_fuzz_hf_replay PRIVATE ${TS_W_ROOT}/tests)
target_link_libraries(twostroke_fuzz_hf_replay PRIVATE twostroke_weights)
add_dependencies(tests twostroke_fuzz_hf_replay)
add_test(NAME fuzz_hf_replay COMMAND twostroke_fuzz_hf_replay 5000 1 ${TS_W_ROOT}/fuzz/corpus/hf)
set_tests_properties(fuzz_hf_replay PROPERTIES LABELS host)

if(TWOSTROKE_ENABLE_GPU OR TWOSTROKE_ENABLE_METAL)
  add_library(twostroke_weights_loader STATIC ${TS_W_ROOT}/src/weights/loader.cpp)
  target_link_libraries(twostroke_weights_loader PUBLIC twostroke_weights twostroke_backend)

  if(TWOSTROKE_BUILD_DEV_TOOLS)
    add_executable(2stroke-load ${TS_W_ROOT}/tools/convert/load_main.cpp)
    target_link_libraries(2stroke-load PRIVATE twostroke_weights_loader)
  endif()

  # Uploads a small synthetic file only (never the whole model).
  add_executable(twostroke_tests_weights_gpu
    ${TS_W_ROOT}/tests/test_main.cpp
      ${TS_W_ROOT}/tests/weights/test_weights_gpu.cpp)
  target_link_libraries(twostroke_tests_weights_gpu PRIVATE twostroke_weights_loader)
  add_dependencies(tests twostroke_tests_weights_gpu)
  add_test(NAME weights_gpu COMMAND ${TWOSTROKE_GPU_TEST_PREFIX}
           $<TARGET_FILE:twostroke_tests_weights_gpu>)
  set_tests_properties(weights_gpu PROPERTIES LABELS gpu)
endif()
