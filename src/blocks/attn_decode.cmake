# Decode attention, the KV formats and the rotary positions. Included from src/blocks/CMakeLists.txt.
set(TS_ATTN_TESTS ${PROJECT_SOURCE_DIR}/tests/blocks)

foreach(h blocks/rope.h blocks/kv.h blocks/attn_decode.h blocks/attn_decode_math.h
          blocks/attn_decode_layer.h)
  string(REPLACE "/" "_" stem ${h})
  set(tu ${CMAKE_BINARY_DIR}/header_check/${stem}.cpp)
  file(WRITE ${tu}.in "#include \"${h}\"\n#include \"${h}\"  // include guard check\n")
  configure_file(${tu}.in ${tu} COPYONLY)
  target_sources(twostroke_header_check PRIVATE ${tu})
endforeach()

add_library(twostroke_blocks_attn_host STATIC ${PROJECT_SOURCE_DIR}/src/blocks/attn_decode.cpp
            ${PROJECT_SOURCE_DIR}/src/blocks/attn_decode_layer.cpp)
target_link_libraries(twostroke_blocks_attn_host PUBLIC twostroke_backend)

# The CPU reference of the tests (FP64).
add_library(twostroke_attn_decode_ref STATIC ${TS_ATTN_TESTS}/test_attn_ref.cpp)
target_link_libraries(twostroke_attn_decode_ref PUBLIC twostroke_blocks_attn_host)

add_executable(twostroke_tests_attn_decode_host ${PROJECT_SOURCE_DIR}/tests/test_main.cpp
               ${TS_ATTN_TESTS}/test_attn_host.cpp ${TS_ATTN_TESTS}/test_attn_adapter.cpp)
target_include_directories(twostroke_tests_attn_decode_host PRIVATE ${PROJECT_SOURCE_DIR}/tests)
target_link_libraries(twostroke_tests_attn_decode_host PRIVATE twostroke_attn_decode_ref twostroke_lm twostroke_backend_host)
# The settled reference of the model (src/ref/qwen3.*), where it is built.
target_link_libraries(twostroke_tests_attn_decode_host PRIVATE twostroke_ref_qwen3)
add_dependencies(tests twostroke_tests_attn_decode_host)
add_test(NAME attn_decode_host COMMAND twostroke_tests_attn_decode_host)
set_tests_properties(attn_decode_host PROPERTIES LABELS host)

# The checking half of the GPU tests (skips without records).
add_executable(twostroke_tests_attn_decode_check ${PROJECT_SOURCE_DIR}/tests/test_main.cpp
               ${TS_ATTN_TESTS}/test_attn_gpu.cpp)
target_compile_definitions(twostroke_tests_attn_decode_check PRIVATE TS_ATTN_RECORD=0)
target_link_libraries(twostroke_tests_attn_decode_check PRIVATE twostroke_attn_decode_ref)
add_dependencies(tests twostroke_tests_attn_decode_check)

# Records without a device, from the host emulation: they test the recording and the checks (test_attn_records.sh).
add_executable(twostroke_tests_attn_decode_emu ${PROJECT_SOURCE_DIR}/tests/test_main.cpp
               ${TS_ATTN_TESTS}/test_attn_gpu.cpp)
target_compile_definitions(twostroke_tests_attn_decode_emu PRIVATE TS_ATTN_RECORD=2)
target_link_libraries(twostroke_tests_attn_decode_emu PRIVATE twostroke_attn_decode_ref)
add_dependencies(tests twostroke_tests_attn_decode_emu)
foreach(t twostroke_attn_decode_ref twostroke_tests_attn_decode_host twostroke_tests_attn_decode_check
          twostroke_tests_attn_decode_emu)
  target_compile_options(${t} PRIVATE -ffp-contract=off)
endforeach()
add_test(NAME attn_decode_records COMMAND ${TS_ATTN_TESTS}/test_attn_records.sh
         $<TARGET_FILE:twostroke_tests_attn_decode_emu> $<TARGET_FILE:twostroke_tests_attn_decode_check>)
set_tests_properties(attn_decode_records PROPERTIES LABELS host)

if(TWOSTROKE_ENABLE_GPU)
  add_library(twostroke_blocks_attn STATIC ${PROJECT_SOURCE_DIR}/src/blocks/attn_decode.hip
              ${PROJECT_SOURCE_DIR}/src/blocks/attn_decode_copy_32x8x128.hip
              ${PROJECT_SOURCE_DIR}/src/blocks/attn_decode_copy_16x8x128.hip)
  target_link_libraries(twostroke_blocks_attn PUBLIC twostroke_blocks_attn_host PRIVATE ${TWOSTROKE_GPU_DEVICE_LIB})

  # Builds for one exact shape: only for the 2 % speed gate, never linked into the engine.
  add_library(twostroke_attn_decode_fixed STATIC ${TS_ATTN_TESTS}/test_attn_fixed_32x8x128.hip
              ${TS_ATTN_TESTS}/test_attn_fixed_16x8x128.hip
              ${TS_ATTN_TESTS}/test_attn_four_chains.hip)
  target_link_libraries(twostroke_attn_decode_fixed PUBLIC twostroke_blocks_attn PRIVATE ${TWOSTROKE_GPU_DEVICE_LIB})

  # Writes records to $TWOSTROKE_ATTN_REC; twostroke_tests_attn_decode_check reads them without a device. Not a ctest.
  add_library(twostroke_attn_decode_kernels STATIC ${TS_ATTN_TESTS}/test_attn_kernels.hip)
  target_link_libraries(twostroke_attn_decode_kernels PUBLIC twostroke_backend PRIVATE ${TWOSTROKE_GPU_DEVICE_LIB})
  add_executable(twostroke_tests_attn_decode_gpu ${PROJECT_SOURCE_DIR}/tests/test_main.cpp
                 ${TS_ATTN_TESTS}/test_attn_gpu.cpp)
  target_compile_definitions(twostroke_tests_attn_decode_gpu PRIVATE TS_ATTN_RECORD=1)
  target_link_libraries(twostroke_tests_attn_decode_gpu PRIVATE twostroke_attn_decode_fixed twostroke_attn_decode_kernels
                        twostroke_attn_decode_ref twostroke_digest)
  add_dependencies(tests twostroke_tests_attn_decode_gpu)

  # Speed and the 2 % gate (not a ctest). Run under tools/gpu-guard.sh.
  add_executable(twostroke_bench_attn_decode ${TS_ATTN_TESTS}/test_attn_bench.cpp)
  target_link_libraries(twostroke_bench_attn_decode PRIVATE twostroke_attn_decode_fixed twostroke_attn_decode_kernels
                        twostroke_attn_decode_ref twostroke_digest)
endif()
