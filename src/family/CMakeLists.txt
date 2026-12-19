# Model families: a folder to the values the core and the blocks need. Host C++, no kernels. After src/weights and src/lm.
add_library(twostroke_family STATIC family.cpp qwen3_dense.cpp)
target_link_libraries(twostroke_family PUBLIC twostroke_lm twostroke_weights)

# The device code from the shared blocks. The launchers come from the device libraries or, in tests, from host ones.
add_library(twostroke_family_blocks STATIC qwen3_blocks.cpp)
target_link_libraries(twostroke_family_blocks PUBLIC twostroke_family twostroke_lm_adapters)
if(TWOSTROKE_ENABLE_GPU OR TWOSTROKE_ENABLE_METAL)
  add_library(twostroke_family_builtin STATIC builtin.cpp qwen3_blocks.cpp qwen3_5.cpp qwen4_moe.cpp minicpm5_moe.cpp nemochonk_moe.cpp nanbeige.cpp gemma4.cpp sensenova_loop.cpp inkling2.cpp)  # as twostroke_lm_blocks: not twostroke_family_blocks
  target_link_libraries(twostroke_family_builtin PUBLIC twostroke_family twostroke_lm_blocks twostroke_model twostroke_vision twostroke_constrain twostroke_spec)
endif()

foreach(h family/qwen3_blocks.h family/builtin.h family/family.h family/recipe.h family/qwen3_dense.h family/nanbeige.h)
  string(REPLACE "/" "_" stem ${h})
  set(tu ${CMAKE_BINARY_DIR}/header_check/${stem}.cpp)
  file(WRITE ${tu}.in "#include \"${h}\"\n#include \"${h}\"  // include guard check\n")
  configure_file(${tu}.in ${tu} COPYONLY)
  target_sources(twostroke_header_check PRIVATE ${tu})
endforeach()
# One test reads a real Qwen3-0.6B folder and SKIPs unless TWOSTROKE_QWEN06_DIR points at one.
add_executable(twostroke_tests_family ${PROJECT_SOURCE_DIR}/tests/test_main.cpp ${PROJECT_SOURCE_DIR}/tests/family/test_family.cpp
  ${PROJECT_SOURCE_DIR}/tests/family/test_family_sw2.cpp ${PROJECT_SOURCE_DIR}/tests/family/test_qsa.cpp)
target_include_directories(twostroke_tests_family PRIVATE ${PROJECT_SOURCE_DIR}/tests)
target_link_libraries(twostroke_tests_family PRIVATE twostroke_family twostroke_backend_host)
add_dependencies(tests twostroke_tests_family)
add_test(NAME family COMMAND twostroke_tests_family)
set_tests_properties(family PROPERTIES LABELS host)
