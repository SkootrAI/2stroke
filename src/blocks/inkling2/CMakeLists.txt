twostroke_mark_cuda_hip()
# The Inkling 2 Mini forward pass (src/blocks/inkling2), the run and parity tools (tools/2stroke-run) and the model
# tests (tests/model). Included from the top-level CMakeLists.txt after the kernel families, the weights
# module and src/ref:
#   add_subdirectory(src/blocks/inkling2)

# layout.h and the forward-pass headers compile on their own.
foreach(h blocks/inkling2/proj.h blocks/inkling2/inkling2_mini.h)
  string(REPLACE "/" "_" stem ${h})
  set(tu ${CMAKE_BINARY_DIR}/header_check/${stem}.cpp)
  file(WRITE ${tu}.in "#include \"${h}\"\n#include \"${h}\"  // include guard check\n")
  configure_file(${tu}.in ${tu} COPYONLY)
  if(TWOSTROKE_ENABLE_GPU)
    target_sources(twostroke_header_check PRIVATE ${tu})
  endif()
endforeach()

if(TWOSTROKE_ENABLE_GPU)
  add_library(twostroke_model STATIC inkling2_mini.cpp proj.cpp model_kernels.hip fused.hip verify.cpp verify_kernels.hip)
  target_link_libraries(twostroke_model PUBLIC twostroke_attn twostroke_moe twostroke_misc twostroke_dense
                        twostroke_blocks_linear twostroke_weights_loader twostroke_backend PRIVATE ${TWOSTROKE_GPU_DEVICE_LIB})
elseif(TWOSTROKE_ENABLE_METAL)
  add_library(twostroke_model STATIC inkling2_mini.cpp proj.cpp verify.cpp metal_inkling2.cpp)
  target_link_libraries(twostroke_model PUBLIC twostroke_attn twostroke_moe twostroke_misc twostroke_dense
                        twostroke_blocks_linear twostroke_weights_loader twostroke_backend)
endif()

if(TWOSTROKE_ENABLE_GPU)

  if(TWOSTROKE_BUILD_DEV_TOOLS)
    add_executable(2stroke-run ${PROJECT_SOURCE_DIR}/tools/2stroke-run/main.cpp ${PROJECT_SOURCE_DIR}/src/cli/common.cpp)
    target_include_directories(2stroke-run PRIVATE ${PROJECT_SOURCE_DIR}/src/cli)
    target_link_libraries(2stroke-run PRIVATE twostroke_model twostroke_ref)
    if(TARGET twostroke_text)
      target_link_libraries(2stroke-run PRIVATE twostroke_text)
      target_compile_definitions(2stroke-run PRIVATE TWOSTROKE_RUN_TEXT=1)
    endif()

    # Golden parity: every golden case against the golden logits and the CPU reference's saved logits.
    add_executable(2stroke-parity ${PROJECT_SOURCE_DIR}/tools/2stroke-run/parity.cpp ${PROJECT_SOURCE_DIR}/src/cli/common.cpp)
    target_include_directories(2stroke-parity PRIVATE ${PROJECT_SOURCE_DIR}/src/cli)
    target_link_libraries(2stroke-parity PRIVATE twostroke_model twostroke_ref)
  endif()

  # GPU tests on the real model file (SKIP when TWOSTROKE_2SW is absent).
  add_executable(twostroke_tests_model_gpu ${PROJECT_SOURCE_DIR}/tests/test_main.cpp
                 ${PROJECT_SOURCE_DIR}/tests/model/test_model_gpu.cpp)
  target_link_libraries(twostroke_tests_model_gpu PRIVATE twostroke_model twostroke_ref twostroke_misc_ref)
  add_dependencies(tests twostroke_tests_model_gpu)
  add_test(NAME model_gpu COMMAND ${TWOSTROKE_GPU_TEST_PREFIX}
           $<TARGET_FILE:twostroke_tests_model_gpu>)
  set_tests_properties(model_gpu PROPERTIES LABELS "gpu;golden")
endif()
