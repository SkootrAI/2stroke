# The core of the block-built models: plain host C++ over src/backend,
# the scheduler and the constraints. Device code comes from src/blocks through lm/step_blocks.h. Included after
# src/sched. Nothing of Inkling links it.
add_library(twostroke_lm STATIC
  kv_type.cpp
  kv_pool.cpp
  step_core.cpp
  lm_runner.cpp
  lm_engine.cpp
  upload.cpp)
target_link_libraries(twostroke_lm PUBLIC twostroke_backend twostroke_sched twostroke_constrain twostroke_weights
                      twostroke_blocks_attn_host)

# lm::Sampler and lm::CoreOps over the block launchers. Host tests take the launchers from tests/lm/host_blocks.cpp.
set(TS_LM_ADAPTERS block_sampler.cpp block_ops.cpp block_attention.cpp dense_forward.cpp)
add_library(twostroke_lm_adapters STATIC ${TS_LM_ADAPTERS})
target_link_libraries(twostroke_lm_adapters PUBLIC twostroke_lm twostroke_blocks_matrix)
if(TWOSTROKE_ENABLE_GPU OR TWOSTROKE_ENABLE_METAL)
  # The same sources over the device libraries: a library of its own, so that it comes before the blocks it calls on every
  # link line. A program links this one or twostroke_lm_adapters, never both.
  add_library(twostroke_lm_blocks STATIC ${TS_LM_ADAPTERS} hybrid_forward.cpp)
  target_link_libraries(twostroke_lm_blocks PUBLIC twostroke_lm twostroke_blocks_matrix twostroke_blocks twostroke_blocks_linear
                        twostroke_blocks_attn_kv)
endif()

# The host backend: tests only.
add_library(twostroke_backend_host STATIC ${PROJECT_SOURCE_DIR}/src/backend/host/host_backend.cpp)
target_link_libraries(twostroke_backend_host PUBLIC twostroke_backend)

foreach(h blocks/step.h blocks/state.h lm/kv_type.h lm/kv_pool.h lm/step_blocks.h lm/step_core.h lm/lm_runner.h
          lm/lm_engine.h lm/attention.h lm/block_attention.h lm/dense_forward.h lm/upload.h lm/block_sampler.h lm/block_ops.h backend/host/host_backend.h)
  string(REPLACE "/" "_" stem ${h})
  set(tu ${CMAKE_BINARY_DIR}/header_check/${stem}.cpp)
  file(WRITE ${tu}.in "#include \"${h}\"\n#include \"${h}\"  // include guard check\n")
  configure_file(${tu}.in ${tu} COPYONLY)
  target_sources(twostroke_header_check PRIVATE ${tu})
endforeach()

add_executable(twostroke_tests_lm
  ${PROJECT_SOURCE_DIR}/tests/test_main.cpp
  ${PROJECT_SOURCE_DIR}/tests/lm/test_host_backend.cpp
  ${PROJECT_SOURCE_DIR}/tests/lm/test_kv_pool.cpp
  ${PROJECT_SOURCE_DIR}/tests/lm/test_step_core.cpp
  ${PROJECT_SOURCE_DIR}/tests/lm/test_lm_runner.cpp
  ${PROJECT_SOURCE_DIR}/tests/lm/test_lm_engine.cpp
  ${PROJECT_SOURCE_DIR}/tests/lm/test_lm_smoke.cpp
  ${PROJECT_SOURCE_DIR}/tests/lm/test_block_adapters.cpp
  ${PROJECT_SOURCE_DIR}/tests/lm/host_blocks.cpp
  ${PROJECT_SOURCE_DIR}/tests/constrain/test_util.cpp)
target_include_directories(twostroke_tests_lm PRIVATE ${PROJECT_SOURCE_DIR}/tests)
target_link_libraries(twostroke_tests_lm PRIVATE twostroke_lm_adapters twostroke_backend_host twostroke_blocks_test_ref)
if(ICU_FOUND)
  target_link_libraries(twostroke_tests_lm PRIVATE ICU::uc ICU::i18n)  # constrain/test_util.cpp
endif()

# The scheduler's own scenarios, unchanged, over the real core: scenarios/engine/fake_runner.h comes first in the path.
add_executable(twostroke_tests_lm_scenarios
  ${PROJECT_SOURCE_DIR}/tests/test_main.cpp
  ${PROJECT_SOURCE_DIR}/tests/engine/test_scheduler.cpp
  ${PROJECT_SOURCE_DIR}/tests/engine/test_prefix_cache.cpp
  ${PROJECT_SOURCE_DIR}/tests/engine/test_prefix_truncate.cpp
  ${PROJECT_SOURCE_DIR}/tests/engine/test_spec_sched.cpp
  ${PROJECT_SOURCE_DIR}/tests/engine/test_device_error.cpp
  ${PROJECT_SOURCE_DIR}/tests/engine/test_reasoning_sched.cpp)
target_include_directories(twostroke_tests_lm_scenarios PRIVATE ${PROJECT_SOURCE_DIR}/tests/lm/scenarios ${PROJECT_SOURCE_DIR}/tests)
target_link_libraries(twostroke_tests_lm_scenarios PRIVATE twostroke_lm twostroke_backend_host)

foreach(t lm lm_scenarios)
  add_dependencies(tests twostroke_tests_${t})
  add_test(NAME ${t} COMMAND twostroke_tests_${t})
  add_test(NAME ${t}_thread COMMAND twostroke_tests_${t})
  set_tests_properties(${t} ${t}_thread PROPERTIES LABELS host)
  set_tests_properties(${t}_thread PROPERTIES ENVIRONMENT "TWOSTROKE_HOST_EXEC=thread")
endforeach()

# Qwen3's chat path over the server, the scheduler and the constraints, on a fake runner (TWOSTROKE_QWEN3_MODEL_DIR).
if(TARGET twostroke_text)
  add_executable(twostroke_tests_qwen3_serve
    ${PROJECT_SOURCE_DIR}/tests/test_main.cpp
    ${PROJECT_SOURCE_DIR}/tests/support/http_client.cpp
    ${PROJECT_SOURCE_DIR}/tests/lm/test_qwen3_serve.cpp)
  target_include_directories(twostroke_tests_qwen3_serve PRIVATE ${PROJECT_SOURCE_DIR}/tests)
  target_link_libraries(twostroke_tests_qwen3_serve PRIVATE twostroke_lm twostroke_server twostroke_text twostroke_stub_vision)
  add_dependencies(tests twostroke_tests_qwen3_serve)
  add_test(NAME qwen3_serve COMMAND twostroke_tests_qwen3_serve)
  set_tests_properties(qwen3_serve PROPERTIES LABELS host)
endif()

# The record process of the sampler tests on the host backend (tests/blocks/sampler_record.cpp): tests the test code.
add_executable(twostroke_sampler_record_host ${PROJECT_SOURCE_DIR}/tests/blocks/sampler_record.cpp ${PROJECT_SOURCE_DIR}/tests/lm/host_blocks.cpp)
target_compile_definitions(twostroke_sampler_record_host PRIVATE TS_SAMPLER_HOST=1)
target_include_directories(twostroke_sampler_record_host PRIVATE ${PROJECT_SOURCE_DIR}/tests)
target_link_libraries(twostroke_sampler_record_host PRIVATE twostroke_backend_host twostroke_blocks_test_ref)
add_dependencies(tests twostroke_sampler_record_host)

if(TWOSTROKE_ENABLE_GPU)
  # The core on a real device with copies in the place of kernels. Run under tools/gpu-guard.sh, on the R9700.
  add_executable(twostroke_tests_lm_gpu ${PROJECT_SOURCE_DIR}/tests/test_main.cpp ${PROJECT_SOURCE_DIR}/tests/lm/test_lm_smoke.cpp)
  target_compile_definitions(twostroke_tests_lm_gpu PRIVATE TWOSTROKE_LM_SMOKE_DEVICE=1)
  target_include_directories(twostroke_tests_lm_gpu PRIVATE ${PROJECT_SOURCE_DIR}/tests)
  target_link_libraries(twostroke_tests_lm_gpu PRIVATE twostroke_lm)
  add_dependencies(tests twostroke_tests_lm_gpu)
  add_test(NAME lm_gpu COMMAND ${TWOSTROKE_GPU_TEST_PREFIX}
           $<TARGET_FILE:twostroke_tests_lm_gpu>)
  set_tests_properties(lm_gpu PROPERTIES LABELS "gpu")
endif()
