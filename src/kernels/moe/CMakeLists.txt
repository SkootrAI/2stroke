twostroke_mark_cuda_hip()
# MoE kernels (router + dispatch, NVFP4 / MXFP8 experts in the T16 layout, weighted sum, mlp_sconv) and
# their host-side format code and CPU references. Included from the top-level CMakeLists.txt after the
# core, backend, kernels and dense targets.

# Host-only part: T16 packing, element decoders, CPU references. Builds in sanitizer builds too.
add_library(twostroke_moe_host STATIC moe_format.cpp)
target_link_libraries(twostroke_moe_host PUBLIC twostroke_dense_host)
# The references follow the reference's rounding points: no contraction of a * b + c into an FMA.
target_compile_options(twostroke_moe_host PRIVATE -ffp-contract=off)

foreach(h kernels/moe/moe_format.h kernels/moe/moe.h)
  string(REPLACE "/" "_" stem ${h})
  set(tu ${CMAKE_BINARY_DIR}/header_check/${stem}.cpp)
  file(WRITE ${tu}.in "#include \"${h}\"\n#include \"${h}\"  // include guard check\n")
  configure_file(${tu}.in ${tu} COPYONLY)
  target_sources(twostroke_header_check PRIVATE ${tu})
endforeach()

add_executable(twostroke_tests_moe_host
  ${PROJECT_SOURCE_DIR}/tests/test_main.cpp
  ${PROJECT_SOURCE_DIR}/tests/moe/test_moe_host.cpp)
target_link_libraries(twostroke_tests_moe_host PRIVATE twostroke_moe_host)
add_dependencies(tests twostroke_tests_moe_host)
add_test(NAME moe_host COMMAND twostroke_tests_moe_host)
set_tests_properties(moe_host PROPERTIES LABELS host)

if(TWOSTROKE_ENABLE_GPU)
  add_library(twostroke_moe STATIC route.hip experts_decode.hip experts_prefill.hip combine.hip moe_util.hip moe_visit.cpp)
  target_link_libraries(twostroke_moe PUBLIC twostroke_moe_host twostroke_backend ${TWOSTROKE_GPU_DEVICE_LIB})
elseif(TWOSTROKE_ENABLE_METAL)
  add_library(twostroke_moe STATIC metal_moe.cpp moe_visit.cpp)
  target_link_libraries(twostroke_moe PUBLIC twostroke_moe_host twostroke_backend)
endif()

if(TWOSTROKE_ENABLE_GPU)

  # The GPU tests also check against the independent CPU reference forward (src/ref) on real weights
  # when the model directory is present; they SKIP otherwise.
  set(TS_MOE_REF_SOURCES
    ${PROJECT_SOURCE_DIR}/src/ref/parallel.cpp ${PROJECT_SOURCE_DIR}/src/ref/gemm.cpp ${PROJECT_SOURCE_DIR}/src/ref/io.cpp
    ${PROJECT_SOURCE_DIR}/src/ref/compare.cpp ${PROJECT_SOURCE_DIR}/src/ref/model.cpp)
  add_library(twostroke_moe_ref STATIC ${TS_MOE_REF_SOURCES})
  target_link_libraries(twostroke_moe_ref PUBLIC twostroke_core)
  target_compile_options(twostroke_moe_ref PRIVATE -O3 -fno-fast-math -ffp-contract=off -march=native)

  if(EXISTS ${PROJECT_SOURCE_DIR}/tests/moe/test_moe_gpu.cpp)
  add_executable(twostroke_tests_moe_gpu
    ${PROJECT_SOURCE_DIR}/tests/test_main.cpp
    ${PROJECT_SOURCE_DIR}/tests/moe/test_moe_gpu.cpp)
  target_link_libraries(twostroke_tests_moe_gpu PRIVATE twostroke_moe twostroke_dense twostroke_moe_ref)
  target_compile_options(twostroke_tests_moe_gpu PRIVATE -ffp-contract=off)
  add_dependencies(tests twostroke_tests_moe_gpu)
  add_test(NAME moe_gpu COMMAND ${TWOSTROKE_GPU_TEST_PREFIX}
           $<TARGET_FILE:twostroke_tests_moe_gpu>)
  set_tests_properties(moe_gpu PROPERTIES LABELS gpu)
  endif()

  if(TWOSTROKE_BUILD_DEV_TOOLS)
    add_executable(bench_moe ${PROJECT_SOURCE_DIR}/tools/bench_moe/main.cpp)
    target_link_libraries(bench_moe PRIVATE twostroke_moe twostroke_dense twostroke_kernels)
  endif()
endif()
