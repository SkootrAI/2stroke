# The size-free linear blocks (embed, norm, linear, SwiGLU, head, step end) and their tests.
# Included from the top-level CMakeLists.txt after src/kernels/dense, src/ref and src/weights. No engine target links
# them yet: the recipe of the first block-built model does.

set(TS_BLOCKS_SRC ${PROJECT_SOURCE_DIR}/src/blocks)
set(TS_BLOCKS_TEST ${PROJECT_SOURCE_DIR}/tests/blocks)

foreach(h blocks/matrix.h blocks/rows.h blocks/embed.h blocks/norm.h blocks/linear.h blocks/mlp.h blocks/head.h
          blocks/gemm_bf16.h blocks/step_end.h blocks/decode_copies.h blocks/decode_split.h blocks/nvfp4.h blocks/nvfp4_table.h blocks/nvfp4_format.h blocks/fp8.h blocks/q8_0.h blocks/gdn.h blocks/moe_ops.h blocks/octane_ops.h blocks/dspark_ops.h blocks/nemochonk_ops.h blocks/nemochonk_dsa.h blocks/pixtral_vision.h)
  string(REPLACE "/" "_" stem ${h})
  set(tu ${CMAKE_BINARY_DIR}/header_check/${stem}.cpp)
  file(WRITE ${tu}.in "#include \"${h}\"\n#include \"${h}\"  // include guard check\n")
  configure_file(${tu}.in ${tu} COPYONLY)
  target_sources(twostroke_header_check PRIVATE ${tu})
endforeach()

# The matrix contract is host code.
add_library(twostroke_blocks_matrix STATIC ${TS_BLOCKS_SRC}/matrix.cpp ${TS_BLOCKS_SRC}/nvfp4_format.cpp)
target_link_libraries(twostroke_blocks_matrix PUBLIC twostroke_core)

add_executable(twostroke_tests_blocks_matrix ${PROJECT_SOURCE_DIR}/tests/test_main.cpp ${TS_BLOCKS_TEST}/test_matrix_host.cpp
               ${TS_BLOCKS_TEST}/test_nvfp4_host.cpp ${TS_BLOCKS_TEST}/test_speed_gate.cpp)
target_link_libraries(twostroke_tests_blocks_matrix PRIVATE twostroke_blocks_matrix)
add_dependencies(tests twostroke_tests_blocks_matrix)
add_test(NAME blocks_matrix COMMAND twostroke_tests_blocks_matrix)
set_tests_properties(blocks_matrix PROPERTIES LABELS host)

# The check part has no device code; without records its tests skip.
add_executable(twostroke_check_blocks_linear ${PROJECT_SOURCE_DIR}/tests/test_main.cpp ${TS_BLOCKS_TEST}/test_linear_gpu.cpp)
target_compile_definitions(twostroke_check_blocks_linear PRIVATE TS_BLOCKS_RECORD=0)
target_link_libraries(twostroke_check_blocks_linear PRIVATE twostroke_ref_qwen3 twostroke_dense_host twostroke_blocks_matrix)
add_dependencies(tests twostroke_check_blocks_linear)
add_test(NAME blocks_linear_check COMMAND twostroke_check_blocks_linear)
set_tests_properties(blocks_linear_check PROPERTIES LABELS host)

add_executable(twostroke_check_blocks_nvfp4 ${PROJECT_SOURCE_DIR}/tests/test_main.cpp ${TS_BLOCKS_TEST}/test_nvfp4_gpu.cpp)
target_compile_definitions(twostroke_check_blocks_nvfp4 PRIVATE TS_BLOCKS_RECORD=0)
target_link_libraries(twostroke_check_blocks_nvfp4 PRIVATE twostroke_ref_qwen3 twostroke_dense_host twostroke_blocks_matrix)
add_dependencies(tests twostroke_check_blocks_nvfp4)
add_test(NAME blocks_nvfp4_check COMMAND twostroke_check_blocks_nvfp4)
set_tests_properties(blocks_nvfp4_check PROPERTIES LABELS host)

if(TWOSTROKE_ENABLE_GPU)
  # A copy of the decode kernel's header with one line added: the output policy may overwrite the size parameters with
  # constants. For the compiled copies of shapes, and for the fixed-size builds of the 2 % gate.
  file(READ ${PROJECT_SOURCE_DIR}/src/kernels/dense/gemv_device.h TS_GEMV_SRC)
  set(TS_GEMV_HEAD "gemv_kernel(GemvParams p, typename Out::Args oa) {")
  string(FIND "${TS_GEMV_SRC}" "${TS_GEMV_HEAD}" TS_GEMV_POS)
  if(TS_GEMV_POS LESS 0)
    message(FATAL_ERROR "blocks: the decode kernel's signature changed; update src/blocks/linear.cmake")
  endif()
  string(REPLACE "${TS_GEMV_HEAD}" "${TS_GEMV_HEAD}\n  Out::fix(p);" TS_GEMV_SRC "${TS_GEMV_SRC}")
  file(WRITE ${CMAKE_BINARY_DIR}/blocks_gen/gemv_device_fixed.h.in "${TS_GEMV_SRC}")
  configure_file(${CMAKE_BINARY_DIR}/blocks_gen/gemv_device_fixed.h.in ${CMAKE_BINARY_DIR}/blocks_gen/gemv_device_fixed.h COPYONLY)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${PROJECT_SOURCE_DIR}/src/kernels/dense/gemv_device.h)

  add_library(twostroke_blocks_linear STATIC
    ${TS_BLOCKS_SRC}/embed.hip ${TS_BLOCKS_SRC}/norm.hip ${TS_BLOCKS_SRC}/gemm_bf16.hip ${TS_BLOCKS_SRC}/step_end.hip
    ${TS_BLOCKS_SRC}/decode_copies.hip ${TS_BLOCKS_SRC}/decode_copies_split.hip ${TS_BLOCKS_SRC}/fp8.hip ${TS_BLOCKS_SRC}/q8_0.hip ${TS_BLOCKS_SRC}/gdn.hip
    ${TS_BLOCKS_SRC}/qwen_vision.hip ${TS_BLOCKS_SRC}/gemma4_ops.hip ${TS_BLOCKS_SRC}/gemma4_vision.hip ${TS_BLOCKS_SRC}/mhc.hip
    ${TS_BLOCKS_SRC}/moe_ops.hip ${TS_BLOCKS_SRC}/octane_ops.hip ${TS_BLOCKS_SRC}/dspark_ops.hip ${TS_BLOCKS_SRC}/qwen4_ops.hip ${TS_BLOCKS_SRC}/nemochonk_ops.hip ${TS_BLOCKS_SRC}/nemochonk_dsa.hip ${TS_BLOCKS_SRC}/pixtral_vision.hip
    ${TS_BLOCKS_SRC}/nvfp4_gemv.hip ${TS_BLOCKS_SRC}/nvfp4_gemv_copies.hip ${TS_BLOCKS_SRC}/nvfp4_gemm.hip ${TS_BLOCKS_SRC}/nvfp4_gemm_table.hip
    ${TS_BLOCKS_SRC}/linear.cpp ${TS_BLOCKS_SRC}/fused_linear.cpp ${TS_BLOCKS_SRC}/mlp.cpp ${TS_BLOCKS_SRC}/head.cpp)
  target_include_directories(twostroke_blocks_linear PRIVATE ${CMAKE_BINARY_DIR}/blocks_gen)
  target_link_libraries(twostroke_blocks_linear PUBLIC twostroke_blocks_matrix twostroke_dense twostroke_backend twostroke_weights PRIVATE ${TWOSTROKE_GPU_DEVICE_LIB})
  if(TWOSTROKE_ENABLE_CUDA AND TARGET CUDA::cublasLt)
    target_link_libraries(twostroke_blocks_linear PRIVATE CUDA::cublasLt)
    target_compile_definitions(twostroke_blocks_linear PRIVATE TS_HAVE_CUBLASLT=1)
  endif()

  # The same kernels compiled for exact sizes: only for the 2 % gate and its tests, never linked into the engine.
  add_library(twostroke_blocks_linear_fixed STATIC ${TS_BLOCKS_TEST}/linear_fixed.hip ${TS_BLOCKS_TEST}/linear_fixed_gemv.hip
              ${TS_BLOCKS_TEST}/linear_fixed_nvfp4.hip ${TS_BLOCKS_TEST}/read_patterns.hip ${TS_BLOCKS_TEST}/linear_fixed_gemv_split.hip)
  target_include_directories(twostroke_blocks_linear_fixed PRIVATE ${CMAKE_BINARY_DIR}/blocks_gen)
  target_link_libraries(twostroke_blocks_linear_fixed PUBLIC twostroke_blocks_linear PRIVATE ${TWOSTROKE_GPU_DEVICE_LIB})
  target_sources(twostroke_blocks_linear_fixed PRIVATE ${TS_BLOCKS_TEST}/nvfp4_waves.hip ${TS_BLOCKS_TEST}/nvfp4_table_fixed.hip)

  # The GPU part only runs kernels and writes records (tests/blocks/linear_rig.h); it is not a ctest. Run it under
  # tools/gpu-guard.sh 0, then twostroke_check_blocks_linear.
  add_executable(twostroke_record_blocks_linear ${PROJECT_SOURCE_DIR}/tests/test_main.cpp ${TS_BLOCKS_TEST}/test_linear_gpu.cpp)
  target_compile_definitions(twostroke_record_blocks_linear PRIVATE TS_BLOCKS_RECORD=1)
  target_link_libraries(twostroke_record_blocks_linear PRIVATE twostroke_blocks_linear twostroke_blocks_linear_fixed twostroke_digest)
  add_dependencies(tests twostroke_record_blocks_linear)
  add_executable(twostroke_record_blocks_nvfp4 ${PROJECT_SOURCE_DIR}/tests/test_main.cpp ${TS_BLOCKS_TEST}/test_nvfp4_gpu.cpp)
  target_compile_definitions(twostroke_record_blocks_nvfp4 PRIVATE TS_BLOCKS_RECORD=1)
  target_include_directories(twostroke_record_blocks_nvfp4 PRIVATE ${TS_BLOCKS_TEST})
  target_link_libraries(twostroke_record_blocks_nvfp4 PRIVATE twostroke_blocks_linear twostroke_blocks_linear_fixed twostroke_digest)
  add_dependencies(tests twostroke_record_blocks_nvfp4)

  add_executable(twostroke_bench_matrix_rates ${TS_BLOCKS_TEST}/bench_matrix_rates.cpp ${TS_BLOCKS_TEST}/matrix_rates.hip)
  target_link_libraries(twostroke_bench_matrix_rates PRIVATE twostroke_backend ${TWOSTROKE_GPU_DEVICE_LIB} twostroke_digest)

  # Timing and the 2 % gate (not a ctest): twostroke_bench_blocks_linear [mode], under tools/gpu-guard.sh.
  add_executable(twostroke_bench_blocks_linear ${TS_BLOCKS_TEST}/bench_linear.cpp)
  target_link_libraries(twostroke_bench_blocks_linear PRIVATE twostroke_blocks_linear twostroke_blocks_linear_fixed twostroke_digest)
elseif(TWOSTROKE_ENABLE_METAL)
  add_library(twostroke_blocks_linear STATIC
    ${TS_BLOCKS_SRC}/metal/metal_basic.cpp
    ${TS_BLOCKS_SRC}/metal/metal_linear.cpp
    ${TS_BLOCKS_SRC}/metal/metal_moe.cpp
    ${TS_BLOCKS_SRC}/metal/metal_octane.cpp
    ${TS_BLOCKS_SRC}/metal/metal_q8_0.cpp
    ${TS_BLOCKS_SRC}/metal/metal_dspark.cpp
    ${TS_BLOCKS_SRC}/metal/metal_qwen4.cpp
    ${TS_BLOCKS_SRC}/metal/metal_nemochonk.cpp
    ${TS_BLOCKS_SRC}/metal/metal_nemochonk_dsa.cpp
    ${TS_BLOCKS_SRC}/metal/metal_pixtral_vision.cpp
    ${TS_BLOCKS_SRC}/linear.cpp
    ${TS_BLOCKS_SRC}/fused_linear.cpp
    ${TS_BLOCKS_SRC}/mlp.cpp
    ${TS_BLOCKS_SRC}/head.cpp)
  target_link_libraries(twostroke_blocks_linear PUBLIC twostroke_blocks_matrix twostroke_backend twostroke_weights)
endif()
