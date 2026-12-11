twostroke_mark_cuda_hip()
# Dense matrix kernels (decode GEMV / skinny GEMM, prefill WMMA GEMM) and the Q8G weight format.
# Included from the top-level CMakeLists.txt after the core, backend and kernels targets.

# Host-only part: format, quantizer, CPU references. Builds in sanitizer builds too.
add_library(twostroke_dense_host STATIC dense_format.cpp)
target_link_libraries(twostroke_dense_host PUBLIC twostroke_core)

# Headers that must compile on their own (host headers only; the .hip-only dense_device.h is not).
foreach(h kernels/dense/dense_format.h kernels/dense/dense.h)
  string(REPLACE "/" "_" stem ${h})
  set(tu ${CMAKE_BINARY_DIR}/header_check/${stem}.cpp)
  file(WRITE ${tu}.in "#include \"${h}\"\n#include \"${h}\"  // include guard check\n")
  configure_file(${tu}.in ${tu} COPYONLY)
  target_sources(twostroke_header_check PRIVATE ${tu})
endforeach()

add_executable(twostroke_tests_dense_host
  ${PROJECT_SOURCE_DIR}/tests/test_main.cpp
  ${PROJECT_SOURCE_DIR}/tests/test_dense_format.cpp)
target_link_libraries(twostroke_tests_dense_host PRIVATE twostroke_dense_host)
add_dependencies(tests twostroke_tests_dense_host)
add_test(NAME dense_host COMMAND twostroke_tests_dense_host)
set_tests_properties(dense_host PROPERTIES LABELS host)

if(TWOSTROKE_ENABLE_GPU)
  add_library(twostroke_dense STATIC gemv.hip gemv_wmma.hip gemm.hip dense_util.hip)
  target_link_libraries(twostroke_dense PUBLIC twostroke_dense_host twostroke_backend ${TWOSTROKE_GPU_DEVICE_LIB})
elseif(TWOSTROKE_ENABLE_METAL)
  add_library(twostroke_dense STATIC metal_dense.cpp)
  target_link_libraries(twostroke_dense PUBLIC twostroke_dense_host twostroke_backend)
endif()

if(TWOSTROKE_ENABLE_GPU OR TWOSTROKE_ENABLE_METAL)

  add_executable(twostroke_tests_dense_gpu
    ${PROJECT_SOURCE_DIR}/tests/test_main.cpp
    ${PROJECT_SOURCE_DIR}/tests/test_dense_gpu.cpp)
  target_link_libraries(twostroke_tests_dense_gpu PRIVATE twostroke_dense)
  add_dependencies(tests twostroke_tests_dense_gpu)
  add_test(NAME dense_gpu COMMAND ${TWOSTROKE_GPU_TEST_PREFIX}
           $<TARGET_FILE:twostroke_tests_dense_gpu>)
  set_tests_properties(dense_gpu PROPERTIES LABELS gpu)
endif()

if(TWOSTROKE_ENABLE_GPU)

  if(TWOSTROKE_BUILD_DEV_TOOLS)
    # Benchmark: compares against hipBLASLt / hipBLAS FP16 GEMM when they are installed.
    add_executable(bench_dense ${PROJECT_SOURCE_DIR}/tools/bench_dense/main.cpp)
    target_link_libraries(bench_dense PRIVATE twostroke_dense twostroke_kernels)
    if(hipblaslt_FOUND)
      target_link_libraries(bench_dense PRIVATE roc::hipblaslt)
    endif()
    if(hipblas_FOUND)
      target_link_libraries(bench_dense PRIVATE roc::hipblas)
    endif()
  endif()
endif()
