# The compressed KV formats, host side. Included from src/blocks/CMakeLists.txt.
target_sources(twostroke_blocks_attn_host PRIVATE ${PROJECT_SOURCE_DIR}/src/blocks/attn_kv.cpp)
foreach(h blocks/attn_kv.h blocks/kv_codecs.h blocks/kv_codecs_split.h blocks/kv_codecs_device.h)
  string(REPLACE "/" "_" stem ${h})
  set(tu ${CMAKE_BINARY_DIR}/header_check/${stem}.cpp)
  file(WRITE ${tu}.in "#include \"${h}\"\n#include \"${h}\"  // include guard check\n")
  configure_file(${tu}.in ${tu} COPYONLY)
  target_sources(twostroke_header_check PRIVATE ${tu})
endforeach()

add_executable(twostroke_tests_kv_codecs ${PROJECT_SOURCE_DIR}/tests/test_main.cpp ${TS_BLOCKS_TESTS}/test_kv_codecs.cpp
               ${TS_BLOCKS_TESTS}/test_kv_codecs_split.cpp
               ${TS_BLOCKS_TESTS}/test_kv_codecs_device.cpp ${TS_BLOCKS_TESTS}/test_attn_kv_host.cpp)
target_link_libraries(twostroke_tests_kv_codecs PRIVATE twostroke_blocks_attn_host)
target_compile_options(twostroke_tests_kv_codecs PRIVATE -ffp-contract=off)
add_dependencies(tests twostroke_tests_kv_codecs)
add_test(NAME kv_codecs COMMAND twostroke_tests_kv_codecs)
set_tests_properties(kv_codecs PROPERTIES LABELS host)

# The checking half of the kernel tests (skips without records); the host device layer makes records (tests/blocks/emu_kv/run.sh).
add_executable(twostroke_tests_attn_kv_check ${PROJECT_SOURCE_DIR}/tests/test_main.cpp ${TS_BLOCKS_TESTS}/test_attn_kv.cpp)
target_compile_definitions(twostroke_tests_attn_kv_check PRIVATE TS_ATTN_RECORD=0 TS_ATTN_RIG_KV=1)
target_link_libraries(twostroke_tests_attn_kv_check PRIVATE twostroke_attn_decode_ref)
target_compile_options(twostroke_tests_attn_kv_check PRIVATE -ffp-contract=off)
add_dependencies(tests twostroke_tests_attn_kv_check)

if(TWOSTROKE_ENABLE_GPU)
  # The attention kernels of the compressed formats. The tests' library has FP16 through the policy too; a program links one of them.
  foreach(f policy_fp16 fp16_int8 int8_pair fp16_int4s fp16_nvfp4s int4 nvfp4 turbo4)
    set(kernels)
    foreach(k decode prefill)
      foreach(c "" _copy_32x8x128 _copy_16x8x128)
        list(APPEND kernels ${PROJECT_SOURCE_DIR}/src/blocks/attn_${k}_kv_${f}${c}.hip)
      endforeach()
    endforeach()
    if(f STREQUAL policy_fp16)
      set(TS_KV_POLICY_KERNELS ${kernels})
    else()
      list(APPEND TS_KV_KERNELS ${kernels})
    endif()
  endforeach()
  add_library(twostroke_blocks_attn_kv_kernels STATIC ${TS_KV_KERNELS})
  target_link_libraries(twostroke_blocks_attn_kv_kernels PUBLIC twostroke_blocks_attn_host PRIVATE ${TWOSTROKE_GPU_DEVICE_LIB})
  add_library(twostroke_blocks_attn_kv STATIC ${PROJECT_SOURCE_DIR}/src/blocks/attn_kv_launch.cpp)
  target_link_libraries(twostroke_blocks_attn_kv PUBLIC twostroke_blocks_attn_kv_kernels twostroke_blocks_attn twostroke_blocks_attn_prefill)
  add_library(twostroke_blocks_attn_kv_test STATIC ${PROJECT_SOURCE_DIR}/src/blocks/attn_kv_launch.cpp ${TS_KV_POLICY_KERNELS})
  target_compile_definitions(twostroke_blocks_attn_kv_test PRIVATE TS_KV_WITH_POLICY=1)
  target_link_libraries(twostroke_blocks_attn_kv_test PUBLIC twostroke_blocks_attn_kv_kernels twostroke_blocks_attn twostroke_blocks_attn_prefill
                        PRIVATE ${TWOSTROKE_GPU_DEVICE_LIB})

  # Writes records to $TWOSTROKE_ATTN_REC; twostroke_tests_attn_kv_check reads them without a device. Not a ctest.
  add_executable(twostroke_tests_attn_kv_gpu ${PROJECT_SOURCE_DIR}/tests/test_main.cpp ${TS_BLOCKS_TESTS}/test_attn_kv.cpp)
  target_compile_definitions(twostroke_tests_attn_kv_gpu PRIVATE TS_ATTN_RECORD=1 TS_ATTN_RIG_KV=1)
  target_link_libraries(twostroke_tests_attn_kv_gpu PRIVATE twostroke_blocks_attn_kv_test twostroke_attn_prefill_fixed twostroke_attn_decode_fixed
                        twostroke_attn_decode_kernels twostroke_attn_decode_ref twostroke_digest)
  add_dependencies(tests twostroke_tests_attn_kv_gpu)

  # The FP16 tests, every step by the kernels for any size, or by FP16 through the policy: the same bytes (kv_policy_device.sh).
  add_executable(twostroke_tests_attn_decode_policy_gpu ${PROJECT_SOURCE_DIR}/tests/test_main.cpp ${TS_BLOCKS_TESTS}/test_attn_gpu.cpp)
  add_executable(twostroke_tests_attn_prefill_policy_gpu ${PROJECT_SOURCE_DIR}/tests/test_main.cpp ${TS_BLOCKS_TESTS}/test_attn_prefill.cpp
                 ${TS_BLOCKS_TESTS}/test_wmma_probe.cpp)
  # Speed and the 2 % gate (not a ctest). Run under tools/gpu-guard.sh.
  add_executable(twostroke_bench_attn_kv ${TS_BLOCKS_TESTS}/test_attn_kv_bench.cpp)
  foreach(t twostroke_tests_attn_decode_policy_gpu twostroke_tests_attn_prefill_policy_gpu twostroke_bench_attn_kv)
    target_compile_definitions(${t} PRIVATE TS_ATTN_RECORD=1 TS_ATTN_RIG_POLICY=1)
    target_link_libraries(${t} PRIVATE twostroke_blocks_attn_kv_test twostroke_attn_prefill_fixed twostroke_attn_decode_fixed
                          twostroke_attn_decode_kernels twostroke_attn_decode_ref twostroke_digest)
    add_dependencies(tests ${t})
  endforeach()
elseif(TWOSTROKE_ENABLE_METAL)
  add_library(twostroke_blocks_attn_kv STATIC ${PROJECT_SOURCE_DIR}/src/blocks/metal/metal_attn_gdn.cpp)
  target_link_libraries(twostroke_blocks_attn_kv PUBLIC twostroke_blocks_attn_host twostroke_backend)
endif()

# Quality on the CPU reference; SKIPs without TWOSTROKE_QWEN3_MODEL_DIR and TWOSTROKE_QWEN3_GOLDEN_DIR. Compiled like the
# reference, whose bits it must give.
add_executable(twostroke_tests_kv_quality ${PROJECT_SOURCE_DIR}/tests/test_main.cpp ${TS_BLOCKS_TESTS}/test_kv_quality.cpp)
target_link_libraries(twostroke_tests_kv_quality PRIVATE twostroke_ref_qwen3)
target_compile_options(twostroke_tests_kv_quality PRIVATE -O3 -fno-fast-math -ffp-contract=off
                       $<$<BOOL:${TWOSTROKE_REF_NATIVE}>:-march=native>)
add_dependencies(tests twostroke_tests_kv_quality)
add_test(NAME kv_quality COMMAND twostroke_tests_kv_quality)
set_tests_properties(kv_quality PROPERTIES LABELS host)

# The held-out text of the formats (tests/data/held-out).
if(ICU_FOUND)
  add_executable(twostroke_tests_held_out ${PROJECT_SOURCE_DIR}/tests/test_main.cpp ${TS_BLOCKS_TESTS}/test_held_out.cpp)
  target_compile_definitions(twostroke_tests_held_out PRIVATE TWOSTROKE_HELD_OUT_DIR="${PROJECT_SOURCE_DIR}/tests/data/held-out")
  target_link_libraries(twostroke_tests_held_out PRIVATE twostroke_text)
  add_dependencies(tests twostroke_tests_held_out)
  add_test(NAME held_out COMMAND twostroke_tests_held_out)
  set_tests_properties(held_out PROPERTIES LABELS host)
endif()
