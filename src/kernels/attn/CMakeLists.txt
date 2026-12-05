twostroke_mark_cuda_hip()
# Attention kernels: decode and prefill attention with the k / v convs, norms, clips, the
# relative bias, sinks and the output gate, over the paged KV cache of model/layout.h.
# Included from the top-level CMakeLists.txt after src/kernels/dense.

# Host-only part: the CPU reference used by the tests and the benchmark.
add_library(twostroke_attn_host STATIC attn_ref.cpp)
target_link_libraries(twostroke_attn_host PUBLIC twostroke_core twostroke_dense_host)

if(TWOSTROKE_ENABLE_GPU)
  add_library(twostroke_attn STATIC attn.hip attn_decode.hip attn_prefill.hip attn_testing.hip)
  target_link_libraries(twostroke_attn PUBLIC twostroke_attn_host twostroke_backend ${TWOSTROKE_GPU_DEVICE_LIB})
elseif(TWOSTROKE_ENABLE_METAL)
  add_library(twostroke_attn STATIC metal_attn.cpp)
  target_link_libraries(twostroke_attn PUBLIC twostroke_attn_host twostroke_backend)
endif()

if(TWOSTROKE_ENABLE_GPU)

  add_executable(twostroke_tests_attn_gpu
    ${PROJECT_SOURCE_DIR}/tests/test_main.cpp
    ${PROJECT_SOURCE_DIR}/tests/attn/test_attn_gpu.cpp)
  target_link_libraries(twostroke_tests_attn_gpu PRIVATE twostroke_attn)
  add_dependencies(tests twostroke_tests_attn_gpu)
  add_test(NAME attn_gpu COMMAND ${TWOSTROKE_GPU_TEST_PREFIX}
           $<TARGET_FILE:twostroke_tests_attn_gpu>)
  set_tests_properties(attn_gpu PROPERTIES LABELS gpu)

  if(TWOSTROKE_BUILD_DEV_TOOLS)
    add_executable(bench_attn ${PROJECT_SOURCE_DIR}/tools/bench_attn/main.cpp)
    target_link_libraries(bench_attn PRIVATE twostroke_attn)
  endif()
endif()
