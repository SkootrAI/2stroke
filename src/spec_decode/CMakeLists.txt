twostroke_mark_cuda_hip()
# The DSpark drafter (src/spec_decode) and its acceptance / benchmark tool (tools/2stroke-draft). Included from
# the top-level CMakeLists.txt after src/model:
#   add_subdirectory(src/spec_decode)
if(TWOSTROKE_ENABLE_GPU)
  add_library(twostroke_spec STATIC drafter.cpp drafter_kernels.hip dflash2.cpp)
  target_link_libraries(twostroke_spec PUBLIC twostroke_model twostroke_misc twostroke_dense twostroke_blocks_linear
                        twostroke_weights_loader twostroke_backend PRIVATE ${TWOSTROKE_GPU_DEVICE_LIB})
elseif(TWOSTROKE_ENABLE_METAL)
  add_library(twostroke_spec STATIC drafter.cpp metal_drafter.cpp dflash2.cpp)
  target_link_libraries(twostroke_spec PUBLIC twostroke_model twostroke_misc twostroke_dense twostroke_blocks_linear
                        twostroke_weights_loader twostroke_backend)
endif()

if(TARGET twostroke_spec)
  add_executable(twostroke_tests_spec_decode_host
    ${PROJECT_SOURCE_DIR}/tests/test_main.cpp
    ${PROJECT_SOURCE_DIR}/tests/spec_decode/test_spec_decode_host.cpp)
  target_link_libraries(twostroke_tests_spec_decode_host PRIVATE twostroke_spec)
  add_dependencies(tests twostroke_tests_spec_decode_host)
  add_test(NAME spec_decode_host COMMAND twostroke_tests_spec_decode_host)
  set_tests_properties(spec_decode_host PROPERTIES LABELS host)
endif()

if(TWOSTROKE_ENABLE_GPU)

  if(TWOSTROKE_BUILD_DEV_TOOLS AND TARGET twostroke_text)
    add_executable(2stroke-draft ${PROJECT_SOURCE_DIR}/tools/2stroke-draft/main.cpp
                   ${PROJECT_SOURCE_DIR}/src/cli/common.cpp)
    target_include_directories(2stroke-draft PRIVATE ${PROJECT_SOURCE_DIR}/src/cli)
    target_link_libraries(2stroke-draft PRIVATE twostroke_spec twostroke_ref twostroke_text twostroke_misc_ref)
  endif()
endif()
