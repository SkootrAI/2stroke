twostroke_mark_cuda_hip()
# Scoring a model against reference logits on the device, and its tool. After src/family.
add_library(twostroke_parity STATIC golden.cpp parity.cpp kv_compare.cpp)
target_link_libraries(twostroke_parity PUBLIC twostroke_lm twostroke_server)
foreach(h parity/golden.h parity/parity.h parity/kv_compare.h blocks/score.h)
  string(REPLACE "/" "_" stem ${h})
  set(tu ${CMAKE_BINARY_DIR}/header_check/${stem}.cpp)
  file(WRITE ${tu}.in "#include \"${h}\"\n#include \"${h}\"  // include guard check\n")
  configure_file(${tu}.in ${tu} COPYONLY)
  target_sources(twostroke_header_check PRIVATE ${tu})
endforeach()

# The blocks on the host backend (tests/lm/host_dense.h): the assembled model against the CPU reference, and the scoring.
# One test uses a real Qwen3-0.6B folder and its reference numbers (TWOSTROKE_QWEN06_DIR, TWOSTROKE_QWEN06_GOLDEN).
if(TARGET twostroke_ref_qwen3)
  add_executable(twostroke_tests_assembly
    ${PROJECT_SOURCE_DIR}/tests/test_main.cpp
    ${PROJECT_SOURCE_DIR}/tests/parity/test_parity.cpp
    ${PROJECT_SOURCE_DIR}/tests/parity/test_assembly.cpp
    ${PROJECT_SOURCE_DIR}/tests/parity/test_upload.cpp
    ${PROJECT_SOURCE_DIR}/tests/parity/test_nvfp4_model.cpp
    ${PROJECT_SOURCE_DIR}/tests/parity/test_kv_compare.cpp
    ${PROJECT_SOURCE_DIR}/tests/lm/host_blocks.cpp
    ${PROJECT_SOURCE_DIR}/tests/lm/host_dense.cpp
    ${PROJECT_SOURCE_DIR}/src/blocks/head.cpp)
  target_include_directories(twostroke_tests_assembly PRIVATE ${PROJECT_SOURCE_DIR}/tests)
  target_link_libraries(twostroke_tests_assembly PRIVATE twostroke_parity twostroke_family_blocks twostroke_backend_host
                        twostroke_blocks_test_ref twostroke_ref_qwen3)
  add_dependencies(tests twostroke_tests_assembly)
  add_test(NAME assembly COMMAND twostroke_tests_assembly)
  add_test(NAME assembly_thread COMMAND twostroke_tests_assembly)
  set_tests_properties(assembly assembly_thread PROPERTIES LABELS host)
  set_tests_properties(assembly_thread PROPERTIES ENVIRONMENT "TWOSTROKE_HOST_EXEC=thread")
endif()

if(TWOSTROKE_ENABLE_GPU)
  if(TWOSTROKE_ENABLE_CUDA)
    set_source_files_properties(${PROJECT_SOURCE_DIR}/src/blocks/score.hip PROPERTIES LANGUAGE CUDA)
  endif()
  add_library(twostroke_blocks_score STATIC ${PROJECT_SOURCE_DIR}/src/blocks/score.hip)
  target_link_libraries(twostroke_blocks_score PUBLIC twostroke_backend PRIVATE ${TWOSTROKE_GPU_DEVICE_LIB})
  if(TWOSTROKE_BUILD_DEV_TOOLS)
    add_executable(2stroke-score ${PROJECT_SOURCE_DIR}/tools/2stroke-score/main.cpp)
    target_link_libraries(2stroke-score PRIVATE twostroke_parity twostroke_family_builtin twostroke_lm_blocks twostroke_blocks_score)
  endif()
endif()
