twostroke_mark_cuda_hip()
# The vision path (src/vision): PNG / JPEG decoding, preprocessing, the CPU reference of the vision tower,
# the GPU encoder (vision tower + projector) and their tests (tests/vision). Included from the top-level
# CMakeLists.txt after src/ref, src/weights and src/model:
#   add_subdirectory(src/vision)
# The vision tensors' binder and upload (src/weights/vision_weights.*) are built here, not in src/weights.

# Host: decoding (system libpng / libjpeg-turbo, dynamic) and preprocessing. The preprocessing tables follow
# the float32 rounding points of the model definition, so no fused multiply-adds.
add_library(twostroke_vision_image STATIC decode.cpp preprocess.cpp video_decode.cpp)
target_link_libraries(twostroke_vision_image PUBLIC twostroke_core)
if(PNG_FOUND)
  target_link_libraries(twostroke_vision_image PUBLIC PNG::PNG)
endif()
if(JPEG_FOUND)
  target_link_libraries(twostroke_vision_image PUBLIC JPEG::JPEG)
endif()
set_source_files_properties(preprocess.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;-fno-fast-math")

foreach(h vision/preprocess.h)
  string(REPLACE "/" "_" stem ${h})
  set(tu ${CMAKE_BINARY_DIR}/header_check/${stem}.cpp)
  file(WRITE ${tu}.in "#include \"${h}\"\n#include \"${h}\"  // include guard check\n")
  configure_file(${tu}.in ${tu} COPYONLY)
  target_sources(twostroke_header_check PRIVATE ${tu})
endforeach()

# The vision tensors of a .2sw file and the CPU reference of the tower (tests and parity work only).
add_library(twostroke_vision_weights STATIC ${PROJECT_SOURCE_DIR}/src/weights/vision_weights.cpp)
target_link_libraries(twostroke_vision_weights PUBLIC twostroke_vision_image twostroke_weights twostroke_backend)
add_library(twostroke_vision_ref STATIC vision_ref.cpp)
target_link_libraries(twostroke_vision_ref PUBLIC twostroke_vision_weights twostroke_ref)
target_compile_options(twostroke_vision_ref PRIVATE -O3 -ffp-contract=off -fno-fast-math)

add_executable(twostroke_tests_vision_host
  ${PROJECT_SOURCE_DIR}/tests/test_main.cpp
  ${PROJECT_SOURCE_DIR}/tests/vision/test_vision_decode.cpp
  ${PROJECT_SOURCE_DIR}/tests/vision/test_vision_preprocess.cpp)
target_link_libraries(twostroke_tests_vision_host PRIVATE twostroke_vision_ref)
target_compile_options(twostroke_tests_vision_host PRIVATE -ffp-contract=off)
add_dependencies(tests twostroke_tests_vision_host)
add_test(NAME vision_host COMMAND twostroke_tests_vision_host)
set_tests_properties(vision_host PROPERTIES LABELS host)

# The GPU encoder: vision tower + projector on one device (encoder.h), its kernels (vision_kernels.h) and
# the GPU tests (golden image, timing; the end-to-end test also builds model::Model).
if(TWOSTROKE_ENABLE_GPU)
  add_library(twostroke_vision STATIC encoder.cpp gemm.hip attention.hip ops.hip)
  target_link_libraries(twostroke_vision PUBLIC twostroke_vision_weights)
  set_source_files_properties(ops.hip PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
elseif(TWOSTROKE_ENABLE_METAL)
  add_library(twostroke_vision STATIC metal_encoder_stub.cpp)
  target_link_libraries(twostroke_vision PUBLIC twostroke_vision_weights)
endif()

if(TWOSTROKE_ENABLE_GPU)

  add_executable(twostroke_tests_vision_gpu
    ${PROJECT_SOURCE_DIR}/tests/test_main.cpp
    ${PROJECT_SOURCE_DIR}/tests/vision/test_vision_gpu.cpp)
  target_link_libraries(twostroke_tests_vision_gpu PRIVATE twostroke_vision twostroke_vision_ref twostroke_ref)
  add_dependencies(tests twostroke_tests_vision_gpu)
  add_test(NAME vision_gpu COMMAND ${TWOSTROKE_GPU_TEST_PREFIX}
           $<TARGET_FILE:twostroke_tests_vision_gpu>)
  set_tests_properties(vision_gpu PROPERTIES LABELS "gpu;golden")
endif()

# End to end on the real model: image.png -> encoder -> model::Model -> logits against the golden image case.
if(TWOSTROKE_ENABLE_GPU AND TARGET twostroke_model)
  add_executable(twostroke_tests_vision_e2e
    ${PROJECT_SOURCE_DIR}/tests/test_main.cpp
    ${PROJECT_SOURCE_DIR}/tests/vision/test_vision_e2e.cpp)
  target_link_libraries(twostroke_tests_vision_e2e PRIVATE twostroke_vision twostroke_model twostroke_ref)
  add_dependencies(tests twostroke_tests_vision_e2e)
  add_test(NAME vision_e2e COMMAND ${TWOSTROKE_GPU_TEST_PREFIX}
           $<TARGET_FILE:twostroke_tests_vision_e2e>)
  set_tests_properties(vision_e2e PROPERTIES LABELS "gpu;golden")

  # Parity scoring: every golden prompt as served, pooled one-shot scores and the thresholds.
  if(TWOSTROKE_BUILD_DEV_TOOLS)
    add_executable(2stroke-t1 ${PROJECT_SOURCE_DIR}/tools/2stroke-run/t1.cpp ${PROJECT_SOURCE_DIR}/src/cli/common.cpp)
    target_include_directories(2stroke-t1 PRIVATE ${PROJECT_SOURCE_DIR}/src/cli)
    target_link_libraries(2stroke-t1 PRIVATE twostroke_vision twostroke_model twostroke_ref)
  endif()
endif()

# libFuzzer target for the decoders (-DTWOSTROKE_FUZZ=ON, clang; use with ASan/UBSan). decode.cpp is
# compiled into the target so it gets coverage instrumentation.
add_executable(twostroke_fuzz_image_replay ${PROJECT_SOURCE_DIR}/fuzz/fuzz_image.cpp ${PROJECT_SOURCE_DIR}/fuzz/replay_main.cpp)
target_link_libraries(twostroke_fuzz_image_replay PRIVATE twostroke_vision_image)
add_dependencies(tests twostroke_fuzz_image_replay)
add_test(NAME fuzz_image_replay COMMAND twostroke_fuzz_image_replay 2000 1 ${PROJECT_SOURCE_DIR}/fuzz/corpus/image)
set_tests_properties(fuzz_image_replay PROPERTIES LABELS host)

if(TWOSTROKE_FUZZ)
  add_executable(fuzz_image ${PROJECT_SOURCE_DIR}/fuzz/fuzz_image.cpp decode.cpp)
  target_link_libraries(fuzz_image PRIVATE twostroke_core)
  if(PNG_FOUND)
    target_link_libraries(fuzz_image PRIVATE PNG::PNG)
  endif()
  if(JPEG_FOUND)
    target_link_libraries(fuzz_image PRIVATE JPEG::JPEG)
  endif()
  target_compile_options(fuzz_image PRIVATE -fsanitize=fuzzer)
  target_link_options(fuzz_image PRIVATE -fsanitize=fuzzer)
endif()
