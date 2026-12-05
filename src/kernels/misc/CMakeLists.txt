twostroke_mark_cuda_hip()
if(TWOSTROKE_ENABLE_CUDA)
  set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/../sampling/sample.hip PROPERTIES LANGUAGE CUDA)
endif()
# misc kernels (embedding, depth reads + message gates + norms, branch convs, final read, LM head) and
# the on-device sampler (src/kernels/sampling), with their tests (tests/misc).
# Included from the top-level CMakeLists.txt after src/kernels/dense:
#   add_subdirectory(src/kernels/misc)

set(TS_MISC_TESTS ${PROJECT_SOURCE_DIR}/tests/misc)

# Headers that must compile on their own (host headers).
foreach(h kernels/misc/misc.h kernels/sampling/sampling.h kernels/sampling/philox.h blocks/inkling2/layout.h)
  string(REPLACE "/" "_" stem ${h})
  set(tu ${CMAKE_BINARY_DIR}/header_check/${stem}.cpp)
  file(WRITE ${tu}.in "#include \"${h}\"\n#include \"${h}\"  // include guard check\n")
  configure_file(${tu}.in ${tu} COPYONLY)
  target_sources(twostroke_header_check PRIVATE ${tu})
endforeach()

# Host-only tests: the CPU references themselves and the RNG.
add_library(twostroke_misc_ref STATIC ${TS_MISC_TESTS}/misc_ref.cpp ${TS_MISC_TESTS}/sampling_ref.cpp)
target_link_libraries(twostroke_misc_ref PUBLIC twostroke_core twostroke_dense_host)
# The references keep the separate fp32 roundings of the model definition.
target_compile_options(twostroke_misc_ref PRIVATE -ffp-contract=off)

add_executable(twostroke_tests_misc_host ${PROJECT_SOURCE_DIR}/tests/test_main.cpp ${TS_MISC_TESTS}/test_sampling_host.cpp
               ${TS_MISC_TESTS}/test_incgamma.cpp)
target_link_libraries(twostroke_tests_misc_host PRIVATE twostroke_misc_ref)
target_compile_options(twostroke_tests_misc_host PRIVATE -ffp-contract=off)
add_dependencies(tests twostroke_tests_misc_host)
add_test(NAME misc_host COMMAND twostroke_tests_misc_host)
set_tests_properties(misc_host PROPERTIES LABELS host)

if(TWOSTROKE_ENABLE_GPU)
  add_library(twostroke_misc STATIC
    misc.hip
    depth.hip
    ${PROJECT_SOURCE_DIR}/src/kernels/sampling/sample.hip)
  target_link_libraries(twostroke_misc PUBLIC twostroke_dense twostroke_backend PRIVATE ${TWOSTROKE_GPU_DEVICE_LIB})
elseif(TWOSTROKE_ENABLE_METAL)
  add_library(twostroke_misc STATIC
    metal_misc.cpp
    ${PROJECT_SOURCE_DIR}/src/kernels/sampling/metal_sample.cpp)
  target_link_libraries(twostroke_misc PUBLIC twostroke_dense twostroke_backend)
endif()

if(TWOSTROKE_ENABLE_GPU)

  add_executable(twostroke_tests_misc_gpu
    ${PROJECT_SOURCE_DIR}/tests/test_main.cpp
    ${TS_MISC_TESTS}/test_misc_gpu.cpp
    ${TS_MISC_TESTS}/test_sampling_gpu.cpp)
  target_link_libraries(twostroke_tests_misc_gpu PRIVATE twostroke_misc twostroke_misc_ref)
  target_compile_options(twostroke_tests_misc_gpu PRIVATE -ffp-contract=off)
  add_dependencies(tests twostroke_tests_misc_gpu)
  add_test(NAME misc_gpu COMMAND ${TWOSTROKE_GPU_TEST_PREFIX}
           $<TARGET_FILE:twostroke_tests_misc_gpu>)
  set_tests_properties(misc_gpu PROPERTIES LABELS gpu)

  # Golden checks on the real checkpoint and the research-side dumps (SKIP without them). They use the
  # CPU reference's safetensors / .npy readers.
  if(NOT TARGET twostroke_ref)
    add_subdirectory(${PROJECT_SOURCE_DIR}/src/ref ${CMAKE_BINARY_DIR}/ref)
  endif()
  add_executable(twostroke_tests_misc_golden ${PROJECT_SOURCE_DIR}/tests/test_main.cpp ${TS_MISC_TESTS}/test_misc_golden.cpp)
  target_link_libraries(twostroke_tests_misc_golden PRIVATE twostroke_misc twostroke_misc_ref twostroke_ref)
  add_dependencies(tests twostroke_tests_misc_golden)
  add_test(NAME misc_golden COMMAND ${TWOSTROKE_GPU_TEST_PREFIX}
           $<TARGET_FILE:twostroke_tests_misc_golden>)
  set_tests_properties(misc_golden PROPERTIES LABELS "gpu;golden")
endif()

if(TWOSTROKE_ENABLE_GPU)
  # Timing at decode shapes (not a ctest): twostroke_bench_misc [filter], under the GPU lock.
  add_executable(twostroke_bench_misc ${PROJECT_SOURCE_DIR}/tests/test_main.cpp ${TS_MISC_TESTS}/bench_misc.cpp)
  target_link_libraries(twostroke_bench_misc PRIVATE twostroke_misc twostroke_misc_ref)
endif()
