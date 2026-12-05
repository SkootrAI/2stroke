twostroke_mark_cuda_hip()
# Shared blocks of the models that are built from a recipe. No Inkling device file includes a block, and
# no block includes an Inkling header except model/device_error.h.
# Included from the top-level CMakeLists.txt after src/kernels/{dense,misc} (the tests compare with them):
#   add_subdirectory(src/blocks)

set(TS_BLOCKS_TESTS ${PROJECT_SOURCE_DIR}/tests/blocks)

# Headers that must compile on their own (host headers).
foreach(h blocks/philox.h blocks/sampler/sampler.h)
  string(REPLACE "/" "_" stem ${h})
  set(tu ${CMAKE_BINARY_DIR}/header_check/${stem}.cpp)
  file(WRITE ${tu}.in "#include \"${h}\"\n#include \"${h}\"  // include guard check\n")
  configure_file(${tu}.in ${tu} COPYONLY)
  target_sources(twostroke_header_check PRIVATE ${tu})
endforeach()

# CPU references of the blocks; they keep the separate fp32 roundings of the definitions.
add_library(twostroke_blocks_test_ref STATIC ${TS_BLOCKS_TESTS}/sampler_ref.cpp)
target_link_libraries(twostroke_blocks_test_ref PUBLIC twostroke_core)
target_compile_options(twostroke_blocks_test_ref PRIVATE -ffp-contract=off)

add_executable(twostroke_tests_blocks_host ${PROJECT_SOURCE_DIR}/tests/test_main.cpp
               ${TS_BLOCKS_TESTS}/test_sampler_host.cpp)
target_link_libraries(twostroke_tests_blocks_host PRIVATE twostroke_blocks_test_ref twostroke_misc_ref)
target_compile_options(twostroke_tests_blocks_host PRIVATE -ffp-contract=off)
add_dependencies(tests twostroke_tests_blocks_host)
add_test(NAME blocks_host COMMAND twostroke_tests_blocks_host)
set_tests_properties(blocks_host PROPERTIES LABELS host)

# The sampler tests without a device; without records they skip.
foreach(part prepare check)
  add_executable(twostroke_sampler_${part} ${PROJECT_SOURCE_DIR}/tests/test_main.cpp ${TS_BLOCKS_TESTS}/test_sampler_gpu.cpp)
  target_compile_definitions(twostroke_sampler_${part} PRIVATE TS_SAMPLER_CHECK=$<STREQUAL:${part},check>)
  target_link_libraries(twostroke_sampler_${part} PRIVATE twostroke_blocks_test_ref twostroke_dense_host)
  target_compile_options(twostroke_sampler_${part} PRIVATE -ffp-contract=off)
  add_dependencies(tests twostroke_sampler_${part})
endforeach()
add_test(NAME blocks_sampler_check COMMAND twostroke_sampler_check)
set_tests_properties(blocks_sampler_check PROPERTIES LABELS host)

if(TWOSTROKE_ENABLE_GPU)
  add_library(twostroke_blocks STATIC sampler/sampler.hip sampler/copy_slot1.hip sampler/copy_slot2.hip
              sampler/copies.cpp)
  target_link_libraries(twostroke_blocks PUBLIC twostroke_backend PRIVATE ${TWOSTROKE_GPU_DEVICE_LIB})

  # The baselines of the 2 % speed gate and the trial of the empty slot 2: for tests, never linked into the engine.
  add_library(twostroke_sampler_fixed STATIC ${TS_BLOCKS_TESTS}/sampler_fixed_200058.hip
              ${TS_BLOCKS_TESTS}/sampler_fixed_151669.hip
              ${TS_BLOCKS_TESTS}/sampler_fixed_248320.hip ${TS_BLOCKS_TESTS}/sampler_trial_248320.hip)
  target_link_libraries(twostroke_sampler_fixed PUBLIC twostroke_blocks PRIVATE ${TWOSTROKE_GPU_DEVICE_LIB})

  # The GPU process of the sampler tests (tests/blocks/sampler_script.h); not a ctest. Run twostroke_sampler_prepare, this
  # under tools/gpu-guard.sh 0, then twostroke_sampler_check.
  add_executable(twostroke_sampler_record ${TS_BLOCKS_TESTS}/sampler_record.cpp)
  target_link_libraries(twostroke_sampler_record PRIVATE twostroke_blocks twostroke_sampler_fixed twostroke_misc twostroke_digest)
  add_dependencies(tests twostroke_sampler_record)

  # Timing and the 2 % gate (not a ctest): twostroke_bench_blocks [filter], under tools/gpu-guard.sh.
  add_executable(twostroke_bench_blocks ${PROJECT_SOURCE_DIR}/tests/test_main.cpp ${TS_BLOCKS_TESTS}/bench_sampler.cpp)
  target_link_libraries(twostroke_bench_blocks PRIVATE twostroke_blocks twostroke_sampler_fixed twostroke_misc)
elseif(TWOSTROKE_ENABLE_METAL)
  add_library(twostroke_blocks STATIC metal/metal_sampler.cpp)
  target_link_libraries(twostroke_blocks PUBLIC twostroke_backend)
endif()

include(attn_decode.cmake)
include(attn_prefill.cmake)
include(kv_codecs.cmake)
