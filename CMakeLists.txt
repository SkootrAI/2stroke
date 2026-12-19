cmake_minimum_required(VERSION 3.21)

# Release by default (must be set before project() for single-config generators).
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
  set(CMAKE_HIP_ARCHITECTURES "gfx1201;gfx1151" CACHE STRING "AMD GPU targets")
endif()

project(twostroke LANGUAGES CXX)

set(TWOSTROKE_TEST_GPU 0 CACHE STRING "GPU device index for ctest GPU tests")
option(TWOSTROKE_ENABLE_HIP "Build the HIP backend, kernels and GPU tools" ON)
option(TWOSTROKE_ENABLE_CUDA "Build the CUDA backend, kernels and GPU tools" OFF)
option(TWOSTROKE_ENABLE_METAL "Build the Apple Metal backend and MSL kernels" OFF)
option(TWOSTROKE_BUILD_DEV_TOOLS "Build internal benchmark and developer utilities" OFF)
option(TWOSTROKE_ASAN "Build host-only code with AddressSanitizer (turns GPU off)" OFF)
option(TWOSTROKE_UBSAN "Build host-only code with UndefinedBehaviorSanitizer (turns GPU off)" OFF)
option(TWOSTROKE_TSAN "Build host-only code with ThreadSanitizer (turns GPU off; not with ASan)" OFF)
option(TWOSTROKE_WERROR "Treat warnings as errors" OFF)

set(TWOSTROKE_GPU_TEST_PREFIX "")
if(NOT TWOSTROKE_ENABLE_METAL AND NOT APPLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/gpu-guard.sh")
  set(TWOSTROKE_GPU_TEST_PREFIX "${CMAKE_CURRENT_SOURCE_DIR}/tools/gpu-guard.sh" "${TWOSTROKE_TEST_GPU}" 1800)
endif()

if(TWOSTROKE_ENABLE_METAL)
  set(TWOSTROKE_ENABLE_HIP OFF CACHE BOOL "Build the HIP backend, kernels and GPU tools" FORCE)
  set(TWOSTROKE_ENABLE_CUDA OFF CACHE BOOL "Build the CUDA backend, kernels and GPU tools" FORCE)
elseif(TWOSTROKE_ENABLE_CUDA AND TWOSTROKE_ENABLE_HIP)
  message(STATUS "2stroke: TWOSTROKE_ENABLE_CUDA=ON -> TWOSTROKE_ENABLE_HIP=OFF")
  set(TWOSTROKE_ENABLE_HIP OFF CACHE BOOL "Build the HIP backend, kernels and GPU tools" FORCE)
endif()

# Sanitizer builds are host-only: the GPU runtime and device code are not built or linked, so
# reports are about our code only.
if(TWOSTROKE_TSAN AND TWOSTROKE_ASAN)
  message(FATAL_ERROR "TWOSTROKE_TSAN and TWOSTROKE_ASAN cannot be combined")
endif()
if((TWOSTROKE_ASAN OR TWOSTROKE_UBSAN OR TWOSTROKE_TSAN) AND (TWOSTROKE_ENABLE_HIP OR TWOSTROKE_ENABLE_CUDA))
  message(STATUS "2stroke: sanitizer build -> TWOSTROKE_ENABLE_HIP=OFF, TWOSTROKE_ENABLE_CUDA=OFF")
  set(TWOSTROKE_ENABLE_HIP OFF CACHE BOOL "Build the HIP backend, kernels and GPU tools" FORCE)
  set(TWOSTROKE_ENABLE_CUDA OFF CACHE BOOL "Build the CUDA backend, kernels and GPU tools" FORCE)
endif()

set(TWOSTROKE_ENABLE_GPU OFF)
if(TWOSTROKE_ENABLE_HIP OR TWOSTROKE_ENABLE_CUDA)
  set(TWOSTROKE_ENABLE_GPU ON)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_program(TWOSTROKE_CCACHE ccache)
if(TWOSTROKE_CCACHE)
  message(STATUS "2stroke: using ccache ${TWOSTROKE_CCACHE}")
  set(CMAKE_CXX_COMPILER_LAUNCHER ${TWOSTROKE_CCACHE})
  set(CMAKE_HIP_COMPILER_LAUNCHER ${TWOSTROKE_CCACHE})
endif()

if(TWOSTROKE_ENABLE_HIP)
  enable_language(HIP)
  set(CMAKE_HIP_STANDARD 17)
  set(CMAKE_HIP_STANDARD_REQUIRED ON)
  set(CMAKE_HIP_EXTENSIONS OFF)
  # Device code is never built unoptimised: -O0 kernels keep the hostcall argument, and hostcall
  # needs PCIe atomics, which the R9700 on USB4 lacks (the launch fails)..
  set(CMAKE_HIP_FLAGS_DEBUG "-O1 -g" CACHE STRING "" FORCE)
  find_package(hip REQUIRED CONFIG)
  message(STATUS "2stroke: HIP ${hip_VERSION}, architectures ${CMAKE_HIP_ARCHITECTURES}")
elseif(TWOSTROKE_ENABLE_CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "80;89;90;120a" CACHE STRING "NVIDIA GPU targets")
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_EXTENSIONS OFF)
  find_package(CUDAToolkit REQUIRED)
  message(STATUS "2stroke: CUDA ${CUDAToolkit_VERSION}, architectures ${CMAKE_CUDA_ARCHITECTURES}")
elseif(TWOSTROKE_ENABLE_METAL)
  enable_language(OBJCXX)
  set(CMAKE_OBJCXX_STANDARD 17)
  set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
  find_library(TWOSTROKE_METAL_FRAMEWORK Metal REQUIRED)
  find_library(TWOSTROKE_FOUNDATION_FRAMEWORK Foundation REQUIRED)
  message(STATUS "2stroke: Apple Metal backend enabled")
endif()

macro(twostroke_mark_cuda_hip)
  if(TWOSTROKE_ENABLE_CUDA)
    file(GLOB_RECURSE _ts_hip_srcs CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.hip")
    if(_ts_hip_srcs)
      set_source_files_properties(${_ts_hip_srcs} PROPERTIES LANGUAGE CUDA)
    endif()
  endif()
endmacro()
twostroke_mark_cuda_hip()

# ---- optional system libraries (found now, required by the modules that need them later) ------
find_package(ICU COMPONENTS uc i18n QUIET)
find_package(JPEG QUIET)
find_package(PNG QUIET)
if(TWOSTROKE_ENABLE_HIP)
  find_package(hipblas CONFIG QUIET)
  find_package(hipblaslt CONFIG QUIET)
endif()
foreach(dep ICU JPEG PNG hipblas hipblaslt)
  if(${dep}_FOUND)
    message(STATUS "2stroke: found ${dep}")
  else()
    message(STATUS "2stroke: not found: ${dep}")
  endif()
endforeach()

# ---- common compile settings -------------------------------------------------------------------
add_library(twostroke_options INTERFACE)
target_include_directories(twostroke_options INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(twostroke_options INTERFACE
  $<$<NOT:$<COMPILE_LANGUAGE:CUDA>>:-Wall;-Wextra;$<$<BOOL:${TWOSTROKE_WERROR}>:-Werror>>
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
if(TWOSTROKE_ENABLE_GPU)
  target_compile_definitions(twostroke_options INTERFACE TWOSTROKE_HAVE_GPU=1)
endif()
if(TWOSTROKE_ENABLE_HIP)
  target_compile_definitions(twostroke_options INTERFACE TWOSTROKE_HAVE_HIP=1)
elseif(TWOSTROKE_ENABLE_CUDA)
  target_compile_definitions(twostroke_options INTERFACE TWOSTROKE_HAVE_CUDA=1)
  if(CMAKE_CUDA_ARCHITECTURES MATCHES "12[01][af]")
    target_compile_definitions(twostroke_options INTERFACE TS_CUDA_HAVE_SM120A=1)
  endif()
elseif(TWOSTROKE_ENABLE_METAL)
  target_compile_definitions(twostroke_options INTERFACE TWOSTROKE_HAVE_METAL=1)
endif()
foreach(dep ICU JPEG PNG hipblas hipblaslt)
  string(TOUPPER ${dep} DEP)
  if(${dep}_FOUND)
    target_compile_definitions(twostroke_options INTERFACE TWOSTROKE_HAVE_${DEP}=1)
  endif()
endforeach()
set(TWOSTROKE_SAN_FLAGS "")
if(TWOSTROKE_ASAN)
  list(APPEND TWOSTROKE_SAN_FLAGS -fsanitize=address -fno-omit-frame-pointer)
endif()
if(TWOSTROKE_UBSAN)
  list(APPEND TWOSTROKE_SAN_FLAGS -fsanitize=undefined -fno-sanitize-recover=undefined)
endif()
if(TWOSTROKE_TSAN)
  list(APPEND TWOSTROKE_SAN_FLAGS -fsanitize=thread)
endif()
if(TWOSTROKE_SAN_FLAGS)
  target_compile_options(twostroke_options INTERFACE ${TWOSTROKE_SAN_FLAGS} -g)
  target_link_options(twostroke_options INTERFACE ${TWOSTROKE_SAN_FLAGS})
endif()

find_package(Threads REQUIRED)

# ---- host-only libraries -----------------------------------------------------------------------
add_library(twostroke_core STATIC
  src/core/status.cpp
  src/core/log.cpp
  src/core/arena.cpp
  src/core/thread_pool.cpp
  src/core/env.cpp
  src/core/sha256.cpp
  src/core/heap.cpp)
target_link_libraries(twostroke_core PUBLIC twostroke_options Threads::Threads)

add_library(twostroke_engine STATIC
  src/engine/engine.cpp
  src/engine/mock_engine.cpp)
target_link_libraries(twostroke_engine PUBLIC twostroke_core)

# The text module (tokenizer, chat template, response parser) needs ICU for the regex pre-split.
if(ICU_FOUND)
  add_library(twostroke_text STATIC
    src/text/utf8.cpp
    src/text/template_json.cpp
    src/text/nfc.cpp
    src/text/pretokenizer.cpp
    src/text/tokenizer.cpp
    src/text/chat.cpp
    src/text/response_parser.cpp
    src/text/stop_strings.cpp
    src/text/qwen3_chat.cpp
    src/text/qwen4_chat.cpp
    src/text/minicpm5_chat.cpp
    src/text/nanbeige_chat.cpp
    src/text/gemma4_chat.cpp
    src/text/nemochonk_chat.cpp)
  target_link_libraries(twostroke_text PUBLIC twostroke_core ICU::uc ICU::i18n)

  if(TWOSTROKE_BUILD_DEV_TOOLS)
    add_executable(2stroke-tok tools/2stroke-tok/main.cpp)
    target_link_libraries(2stroke-tok PRIVATE twostroke_text)
  endif()
else()
  message(WARNING "2stroke: ICU not found; the text module (tokenizer) is not built")
endif()

# The backend interface; the HIP or CUDA implementation is added when enabled.
add_library(twostroke_backend STATIC src/backend/backend.cpp)
target_link_libraries(twostroke_backend PUBLIC twostroke_core)

if(TWOSTROKE_ENABLE_HIP)
  set(TWOSTROKE_GPU_DEVICE_LIB hip::device)
  # Host-side runtime calls: plain C++ against the HIP host headers.
  target_sources(twostroke_backend PRIVATE src/backend/hip/hip_backend.cpp)
  string(REPLACE ";" "," TS_HIP_ARCHS "${CMAKE_HIP_ARCHITECTURES}")
  set_property(SOURCE src/backend/hip/hip_backend.cpp APPEND PROPERTY COMPILE_DEFINITIONS "TWOSTROKE_HIP_ARCHS=\"${TS_HIP_ARCHS}\"")
  target_link_libraries(twostroke_backend PUBLIC hip::host)

  # Kernels and their launchers (.hip files, device code).
  add_library(twostroke_kernels STATIC src/kernels/smoke.hip)
  target_link_libraries(twostroke_kernels PUBLIC twostroke_backend hip::device)

  if(TWOSTROKE_BUILD_DEV_TOOLS)
    add_executable(2stroke-info tools/2stroke-info/main.cpp)
    target_link_libraries(2stroke-info PRIVATE twostroke_kernels)
  endif()
elseif(TWOSTROKE_ENABLE_CUDA)
  set(TWOSTROKE_GPU_DEVICE_LIB CUDA::cudart)
  target_sources(twostroke_backend PRIVATE src/backend/cuda/cuda_backend.cpp)
  target_link_libraries(twostroke_backend PUBLIC CUDA::cudart)

  add_library(twostroke_kernels STATIC src/kernels/smoke.hip)
  target_link_libraries(twostroke_kernels PUBLIC twostroke_backend CUDA::cudart)

  if(TWOSTROKE_BUILD_DEV_TOOLS)
    add_executable(2stroke-info tools/2stroke-info/main.cpp)
    target_link_libraries(2stroke-info PRIVATE twostroke_kernels)
  endif()
elseif(TWOSTROKE_ENABLE_METAL)
  set(TWOSTROKE_GPU_DEVICE_LIB ${TWOSTROKE_METAL_FRAMEWORK} ${TWOSTROKE_FOUNDATION_FRAMEWORK})
  target_sources(twostroke_backend PRIVATE src/backend/metal/metal_backend.mm)
  set_source_files_properties(src/backend/metal/metal_backend.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
  target_link_libraries(twostroke_backend PUBLIC ${TWOSTROKE_METAL_FRAMEWORK} ${TWOSTROKE_FOUNDATION_FRAMEWORK})

  add_library(twostroke_kernels STATIC src/kernels/smoke_metal.cpp)
  target_link_libraries(twostroke_kernels PUBLIC twostroke_backend)

  if(TWOSTROKE_BUILD_DEV_TOOLS)
    add_executable(2stroke-info tools/2stroke-info/main.cpp)
    target_link_libraries(2stroke-info PRIVATE twostroke_kernels)
  endif()
endif()

# ---- tests -------------------------------------------------------------------------------------
enable_testing()
add_custom_target(tests)

# Each public interface header must compile on its own (catches missing includes).
set(TWOSTROKE_STANDALONE_HEADERS
  core/status.h core/log.h core/timer.h core/span.h core/arena.h core/thread_pool.h core/env.h core/heap.h core/test.h
  backend/backend.h text/tokenizer.h text/chat.h text/chat_format.h text/effort_rules.h engine/engine.h engine/reply_format.h engine/reply_start.h text/qwen3_chat.h text/qwen4_chat.h text/nemochonk_chat.h engine/mock_engine.h engine/reasoning_tracker.h vision/image.h)
set(TWOSTROKE_HEADER_TUS "")
foreach(h ${TWOSTROKE_STANDALONE_HEADERS})
  string(REPLACE "/" "_" stem ${h})
  set(tu ${CMAKE_CURRENT_BINARY_DIR}/header_check/${stem}.cpp)
  file(WRITE ${tu}.in "#include \"${h}\"\n#include \"${h}\"  // include guard check\n")
  configure_file(${tu}.in ${tu} COPYONLY)
  list(APPEND TWOSTROKE_HEADER_TUS ${tu})
endforeach()
add_library(twostroke_header_check OBJECT ${TWOSTROKE_HEADER_TUS})
target_link_libraries(twostroke_header_check PRIVATE twostroke_options)
add_dependencies(tests twostroke_header_check)

add_executable(twostroke_tests_host
  tests/test_main.cpp
  tests/test_framework.cpp
  tests/test_status.cpp
  tests/test_arena.cpp
  tests/test_thread_pool.cpp
  tests/test_env.cpp
  tests/test_log_timer.cpp
  tests/test_mock_engine.cpp
  tests/test_reasoning_tracker.cpp
  tests/test_reply_format.cpp
  tests/test_sha256.cpp
  tests/test_heap.cpp
  tests/test_built_for.cpp)
target_link_libraries(twostroke_tests_host PRIVATE twostroke_engine twostroke_backend)
add_dependencies(tests twostroke_tests_host)
add_test(NAME host COMMAND twostroke_tests_host)
set_tests_properties(host PROPERTIES LABELS host)

if(TARGET twostroke_text)
  # Qwen3's tokenizer.json and reference ids: TWOSTROKE_QWEN3_MODEL_DIR, TWOSTROKE_QWEN3_8B_GOLDEN_DIR,
  # TWOSTROKE_QWEN3_8B_GOLDEN2_DIR.
  # Tests that need the model's tokenizer.json read TWOSTROKE_MODEL_DIR and skip when it is absent.
  add_executable(twostroke_tests_text
    tests/test_main.cpp
    tests/test_text_utf8.cpp
    tests/test_text_json.cpp
    tests/test_text_pretokenizer.cpp
    tests/test_tokenizer.cpp
    tests/test_qwen3_tokenizer.cpp
    tests/test_qwen3_chat.cpp
    tests/test_qwen4_chat.cpp
    tests/test_nemochonk_chat.cpp
    tests/test_chat.cpp
    tests/test_response_parser.cpp
    tests/test_chat_format.cpp)
  target_link_libraries(twostroke_tests_text PRIVATE twostroke_text)
  target_compile_definitions(twostroke_tests_text PRIVATE TWOSTROKE_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  add_dependencies(tests twostroke_tests_text)
  add_test(NAME text COMMAND twostroke_tests_text)
  set_tests_properties(text PROPERTIES LABELS host)

  # The tokenizer fuzz target: with libFuzzer (TWOSTROKE_FUZZ, clang), and always with a small
  # deterministic driver that any compiler builds, as a host test.
  add_executable(twostroke_fuzz_tokenizer_replay fuzz/fuzz_tokenizer.cpp fuzz/replay_main.cpp)
  target_link_libraries(twostroke_fuzz_tokenizer_replay PRIVATE twostroke_text)
  add_test(NAME fuzz_tokenizer_replay COMMAND twostroke_fuzz_tokenizer_replay 20000 1
                                              ${CMAKE_CURRENT_SOURCE_DIR}/fuzz/corpus/tokenizer)
  set_tests_properties(fuzz_tokenizer_replay PROPERTIES LABELS host)
  add_executable(twostroke_fuzz_qwen3_reply_replay fuzz/fuzz_qwen3_reply.cpp fuzz/replay_main.cpp)
  target_link_libraries(twostroke_fuzz_qwen3_reply_replay PRIVATE twostroke_text)
  add_test(NAME fuzz_qwen3_reply_replay COMMAND twostroke_fuzz_qwen3_reply_replay 50000 1
                                                ${CMAKE_CURRENT_SOURCE_DIR}/fuzz/corpus/qwen3_reply)
  set_tests_properties(fuzz_qwen3_reply_replay PROPERTIES LABELS host)
  if(TWOSTROKE_FUZZ)
    add_executable(fuzz_qwen3_reply fuzz/fuzz_qwen3_reply.cpp)
    target_link_libraries(fuzz_qwen3_reply PRIVATE twostroke_text)
    target_compile_options(fuzz_qwen3_reply PRIVATE -fsanitize=fuzzer)
    target_link_options(fuzz_qwen3_reply PRIVATE -fsanitize=fuzzer)
    add_executable(fuzz_tokenizer fuzz/fuzz_tokenizer.cpp)
    target_link_libraries(fuzz_tokenizer PRIVATE twostroke_text)
    target_compile_options(fuzz_tokenizer PRIVATE -fsanitize=fuzzer)
    target_link_options(fuzz_tokenizer PRIVATE -fsanitize=fuzzer)
  endif()
endif()

if(TWOSTROKE_ENABLE_GPU OR TWOSTROKE_ENABLE_METAL)
  add_executable(twostroke_tests_gpu tests/test_main.cpp tests/test_backend_gpu.cpp)
  target_link_libraries(twostroke_tests_gpu PRIVATE twostroke_kernels)
  add_dependencies(tests twostroke_tests_gpu)
  add_test(NAME gpu COMMAND ${TWOSTROKE_GPU_TEST_PREFIX} $<TARGET_FILE:twostroke_tests_gpu>)
  set_tests_properties(gpu PROPERTIES LABELS gpu)
endif()

add_subdirectory(src/kernels/dense)
add_subdirectory(src/kernels/attn)
add_subdirectory(src/kernels/moe)
add_subdirectory(src/ref)
add_subdirectory(src/kernels/misc)
add_subdirectory(src/blocks)
add_subdirectory(src/weights)
add_subdirectory(src/blocks/inkling2)
add_subdirectory(src/spec_decode)
add_subdirectory(src/vision)

# The linear blocks of the block-built models.
include(src/blocks/linear.cmake)

if(TWOSTROKE_ENABLE_GPU OR TWOSTROKE_ENABLE_METAL)
  add_executable(twostroke_tests_metal_ops_gpu
    tests/test_main.cpp
    tests/blocks/test_metal_ops_gpu.cpp)
  target_link_libraries(twostroke_tests_metal_ops_gpu PRIVATE twostroke_blocks_linear twostroke_dense twostroke_blocks_attn_kv)
  add_dependencies(tests twostroke_tests_metal_ops_gpu)
  add_test(NAME metal_ops_gpu COMMAND ${TWOSTROKE_GPU_TEST_PREFIX} $<TARGET_FILE:twostroke_tests_metal_ops_gpu>)
  if(TWOSTROKE_ENABLE_METAL)
    set_tests_properties(metal_ops_gpu PROPERTIES LABELS "gpu;metal")
    set_property(TEST metal_ops_gpu PROPERTY ENVIRONMENT
                 TS_MTL_GQA_FIXED=0 TS_MTL_MOE_T1_FIXED=0 TS_MTL_MOE_T3_FIXED=0 TS_MTL_MOE_GATE_FIXED=0
                 TS_MTL_MOE_FUSED_DOWN=0 TS_MTL_FP8_T3_K2048=0 TS_MTL_FP8_T1_2R=0
                 TS_MTL_HC_FIXED=0 TS_MTL_HC_T3_FIXED=0 TS_MTL_FP8_OUT_FIXED=0 TS_MTL_FP8_GLU_FIXED=0 TS_MTL_FP8_GLU_T3_FIXED=0
                 TS_MTL_FP8_HEAD_FIXED=0 TS_MTL_MOE_ORDERED=0)
    add_test(NAME metal_fp8_wide_2r COMMAND ${TWOSTROKE_GPU_TEST_PREFIX}
             $<TARGET_FILE:twostroke_tests_metal_ops_gpu> qwen4_fp8_wide_projection)
    set_tests_properties(metal_fp8_wide_2r PROPERTIES LABELS "gpu;metal" ENVIRONMENT "TS_MTL_FP8_T1_2R=1")
    add_test(NAME metal_fp8_k2048_specialized COMMAND ${TWOSTROKE_GPU_TEST_PREFIX}
             $<TARGET_FILE:twostroke_tests_metal_ops_gpu> qwen4_fp8_wide_projection)
    set_tests_properties(metal_fp8_k2048_specialized PROPERTIES LABELS "gpu;metal"
                         ENVIRONMENT "TS_MTL_FP8_T1_2R=1;TS_MTL_FP8_T3_K2048=1")
    add_test(NAME metal_fp8_head_specialized COMMAND ${TWOSTROKE_GPU_TEST_PREFIX}
             $<TARGET_FILE:twostroke_tests_metal_ops_gpu> metal_fp8_head_projection)
    set_tests_properties(metal_fp8_head_specialized PROPERTIES LABELS "gpu;metal"
                         ENVIRONMENT "TS_MTL_FP8_T1_2R=0;TS_MTL_FP8_HEAD_FIXED=1")
    add_test(NAME metal_fp8_output_specialized COMMAND ${TWOSTROKE_GPU_TEST_PREFIX}
             $<TARGET_FILE:twostroke_tests_metal_ops_gpu> metal_fp8_output_projections metal_fp8_shared_gate)
    set_tests_properties(metal_fp8_output_specialized PROPERTIES LABELS "gpu;metal"
                         ENVIRONMENT "TS_MTL_FP8_OUT_FIXED=1;TS_MTL_FP8_GLU_FIXED=1;TS_MTL_FP8_GLU_T3_FIXED=1")
    add_test(NAME metal_gqa_specialized COMMAND ${TWOSTROKE_GPU_TEST_PREFIX}
             $<TARGET_FILE:twostroke_tests_metal_ops_gpu> metal_gqa_verify)
    set_tests_properties(metal_gqa_specialized PROPERTIES LABELS "gpu;metal"
                         ENVIRONMENT "TS_MTL_GQA_DECODE=1;TS_MTL_GQA_FIXED=1")
    add_test(NAME metal_hc_fixed COMMAND ${TWOSTROKE_GPU_TEST_PREFIX}
             $<TARGET_FILE:twostroke_tests_metal_ops_gpu> "qwen4_hc_fp8_*")
    set_tests_properties(metal_hc_fixed PROPERTIES LABELS "gpu;metal" ENVIRONMENT "TS_MTL_HC_FIXED=1;TS_MTL_HC_T3_FIXED=1")
    add_test(NAME metal_moe_ordered_specialized COMMAND ${TWOSTROKE_GPU_TEST_PREFIX}
             $<TARGET_FILE:twostroke_tests_metal_ops_gpu> metal_moe_nvfp4_prefill_order)
    set_tests_properties(metal_moe_ordered_specialized PROPERTIES LABELS "gpu;metal"
                         ENVIRONMENT "TS_MTL_MOE_ORDERED=1")
    foreach(case IN ITEMS moe_nvfp4_single_token metal_moe_nvfp4_three_tokens metal_moe_nvfp4_small_batch)
      add_test(NAME ${case}_specialized COMMAND ${TWOSTROKE_GPU_TEST_PREFIX}
               $<TARGET_FILE:twostroke_tests_metal_ops_gpu> ${case})
      set_tests_properties(${case}_specialized PROPERTIES LABELS "gpu;metal"
                           ENVIRONMENT "TS_MTL_MOE_T1_FIXED=1;TS_MTL_MOE_GATE_FIXED=1;TS_MTL_MOE_T3_FIXED=1;TS_MTL_MOE_FUSED_DOWN=1")
    endforeach()
  else()
    set_tests_properties(metal_ops_gpu PROPERTIES LABELS gpu)
    if(TWOSTROKE_ENABLE_HIP)
      set_tests_properties(metal_ops_gpu PROPERTIES ENVIRONMENT "TS_HIP_HC_FIXED=0")
      add_test(NAME hip_hc_fixed COMMAND ${TWOSTROKE_GPU_TEST_PREFIX}
               $<TARGET_FILE:twostroke_tests_metal_ops_gpu> qwen4_hc_fp8_single_token)
      set_tests_properties(hip_hc_fixed PROPERTIES LABELS "gpu;hip" ENVIRONMENT "TS_HIP_HC_FIXED=1")
    endif()
  endif()
endif()

# OpenAI-compatible HTTP server, its tests, fuzz targets and the mock server.
add_subdirectory(src/server)

# Structured output (JSON mode, JSON schema, forced tool calls); before src/sched, whose engine uses it.
add_subdirectory(src/constrain)

# The scheduler, the real engine and 2stroke-serve.
add_subdirectory(src/sched)

# Proof tools for changes that must not touch the model.
if(TWOSTROKE_BUILD_DEV_TOOLS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/2stroke-digest/CMakeLists.txt")
  add_subdirectory(tools/2stroke-digest)
endif()

# The core of the block-built models.
add_subdirectory(src/lm)

# Model families over the core.
add_subdirectory(src/family)

# Comparison with reference logits.
add_subdirectory(src/parity)

# Serving a model folder.
add_subdirectory(src/serve)
