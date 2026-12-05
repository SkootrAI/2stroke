# Prefill attention: the host part, the kernels and their tests. Included from src/blocks/CMakeLists.txt after attn_decode.cmake.
target_sources(twostroke_blocks_attn_host PRIVATE ${PROJECT_SOURCE_DIR}/src/blocks/attn_prefill.cpp)
foreach(h blocks/attn_prefill.h)
  string(REPLACE "/" "_" stem ${h})
  set(tu ${CMAKE_BINARY_DIR}/header_check/${stem}.cpp)
  file(WRITE ${tu}.in "#include \"${h}\"\n#include \"${h}\"  // include guard check\n")
  configure_file(${tu}.in ${tu} COPYONLY)
  target_sources(twostroke_header_check PRIVATE ${tu})
endforeach()
foreach(m check emu)
  add_executable(twostroke_tests_attn_prefill_${m} ${PROJECT_SOURCE_DIR}/tests/test_main.cpp
                 ${TS_ATTN_TESTS}/test_attn_prefill.cpp ${TS_ATTN_TESTS}/test_wmma_probe.cpp)
  target_link_libraries(twostroke_tests_attn_prefill_${m} PRIVATE twostroke_attn_decode_ref)
  target_compile_options(twostroke_tests_attn_prefill_${m} PRIVATE -ffp-contract=off)
  add_dependencies(tests twostroke_tests_attn_prefill_${m})
endforeach()
target_compile_definitions(twostroke_tests_attn_prefill_check PRIVATE TS_ATTN_RECORD=0)
target_compile_definitions(twostroke_tests_attn_prefill_emu PRIVATE TS_ATTN_RECORD=2)
add_test(NAME attn_prefill_records COMMAND ${TS_ATTN_TESTS}/test_attn_prefill_records.sh
         $<TARGET_FILE:twostroke_tests_attn_prefill_emu> $<TARGET_FILE:twostroke_tests_attn_prefill_check>)
set_tests_properties(attn_prefill_records PROPERTIES LABELS host)

if(TWOSTROKE_ENABLE_GPU)
  add_library(twostroke_blocks_attn_prefill STATIC ${PROJECT_SOURCE_DIR}/src/blocks/attn_prefill.hip
              ${PROJECT_SOURCE_DIR}/src/blocks/attn_prefill_copy_32x8x128.hip
              ${PROJECT_SOURCE_DIR}/src/blocks/attn_prefill_copy_16x8x128.hip)
  target_link_libraries(twostroke_blocks_attn_prefill PUBLIC twostroke_blocks_attn_host PRIVATE ${TWOSTROKE_GPU_DEVICE_LIB})

  # The builds for one exact shape (the 2 % gate, never linked into the engine) and the probe of the matrix steps.
  # Writes records to $TWOSTROKE_ATTN_REC; twostroke_tests_attn_prefill_check reads them without a device. Not a ctest.
  add_library(twostroke_attn_prefill_fixed STATIC ${TS_ATTN_TESTS}/test_prefill_fixed_32x8x128.hip
              ${TS_ATTN_TESTS}/test_prefill_fixed_16x8x128.hip
              ${TS_ATTN_TESTS}/test_wmma_probe.hip)
  target_link_libraries(twostroke_attn_prefill_fixed PUBLIC twostroke_blocks_attn_prefill PRIVATE ${TWOSTROKE_GPU_DEVICE_LIB})
  add_executable(twostroke_tests_attn_prefill_gpu ${PROJECT_SOURCE_DIR}/tests/test_main.cpp
                 ${TS_ATTN_TESTS}/test_attn_prefill.cpp ${TS_ATTN_TESTS}/test_wmma_probe.cpp)
  target_compile_definitions(twostroke_tests_attn_prefill_gpu PRIVATE TS_ATTN_RECORD=1)
  target_link_libraries(twostroke_tests_attn_prefill_gpu PRIVATE twostroke_attn_prefill_fixed twostroke_attn_decode_fixed
                        twostroke_attn_decode_kernels twostroke_attn_decode_ref twostroke_digest)
  add_dependencies(tests twostroke_tests_attn_prefill_gpu)

  # Speed and the 2 % gate (not a ctest). Run under tools/gpu-guard.sh.
  add_executable(twostroke_bench_attn_prefill ${TS_ATTN_TESTS}/test_prefill_bench.cpp)
  target_link_libraries(twostroke_bench_attn_prefill PRIVATE twostroke_attn_prefill_fixed twostroke_attn_decode_fixed
                        twostroke_attn_decode_kernels twostroke_attn_decode_ref twostroke_digest)
endif()
