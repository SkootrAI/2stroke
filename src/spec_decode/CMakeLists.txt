twostroke_mark_cuda_hip()
# The DSpark drafter (src/spec_decode) and its acceptance / benchmark tool (tools/2stroke-draft). Included from
# the top-level CMakeLists.txt after src/model:
#   add_subdirectory(src/spec_decode)
if(TWOSTROKE_ENABLE_GPU)
  add_library(twostroke_spec STATIC drafter.cpp drafter_kernels.hip)
  target_link_libraries(twostroke_spec PUBLIC twostroke_model twostroke_misc twostroke_dense twostroke_weights_loader
                        twostroke_backend PRIVATE ${TWOSTROKE_GPU_DEVICE_LIB})
elseif(TWOSTROKE_ENABLE_METAL)
  add_library(twostroke_spec STATIC drafter.cpp metal_drafter.cpp)
  target_link_libraries(twostroke_spec PUBLIC twostroke_model twostroke_misc twostroke_dense twostroke_weights_loader
                        twostroke_backend)
endif()

if(TWOSTROKE_ENABLE_GPU)

  if(TWOSTROKE_BUILD_DEV_TOOLS AND TARGET twostroke_text)
    add_executable(2stroke-draft ${PROJECT_SOURCE_DIR}/tools/2stroke-draft/main.cpp
                   ${PROJECT_SOURCE_DIR}/src/cli/common.cpp)
    target_include_directories(2stroke-draft PRIVATE ${PROJECT_SOURCE_DIR}/src/cli)
    target_link_libraries(2stroke-draft PRIVATE twostroke_spec twostroke_ref twostroke_text twostroke_misc_ref)
  endif()
endif()
