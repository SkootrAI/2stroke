# Serving a model folder, without a device. After src/family and src/server. Needs the text module.
if(TARGET twostroke_text)
  add_library(twostroke_serve_folder STATIC folder_serve.cpp)
  target_link_libraries(twostroke_serve_folder PUBLIC twostroke_family twostroke_server twostroke_text)
  set(tu ${CMAKE_BINARY_DIR}/header_check/serve_folder_serve.h.cpp)
  file(WRITE ${tu}.in "#include \"serve/folder_serve.h\"\n#include \"serve/folder_serve.h\"  // include guard check\n")
  configure_file(${tu}.in ${tu} COPYONLY)
  target_sources(twostroke_header_check PRIVATE ${tu})

  # End to end on the host device with fake blocks. The real tokenizer and template: TWOSTROKE_QWEN06_DIR, else SKIP.
  add_executable(twostroke_tests_serve
    ${PROJECT_SOURCE_DIR}/tests/test_main.cpp
    ${PROJECT_SOURCE_DIR}/tests/support/http_client.cpp
    ${PROJECT_SOURCE_DIR}/tests/serve/test_folder_serve.cpp
    ${PROJECT_SOURCE_DIR}/tests/lm/host_blocks.cpp
    ${PROJECT_SOURCE_DIR}/tests/lm/host_dense.cpp
    ${PROJECT_SOURCE_DIR}/src/blocks/head.cpp)
  target_include_directories(twostroke_tests_serve PRIVATE ${PROJECT_SOURCE_DIR}/tests)
  target_link_libraries(twostroke_tests_serve PRIVATE twostroke_serve_folder twostroke_family_blocks twostroke_blocks_test_ref twostroke_backend_host twostroke_server twostroke_stub_vision)
  add_dependencies(tests twostroke_tests_serve)
  add_test(NAME serve COMMAND twostroke_tests_serve)
  set_tests_properties(serve PROPERTIES LABELS host)

  # Unified 2stroke CLI (build/2stroke): interactive menu, serve, chat, pull, catalog, pack, models.
  if(TWOSTROKE_ENABLE_GPU OR TWOSTROKE_ENABLE_METAL)
    add_executable(2stroke
      ${PROJECT_SOURCE_DIR}/src/cli/main.cpp
      ${PROJECT_SOURCE_DIR}/src/cli/folder_main.cpp)
    target_compile_definitions(2stroke PRIVATE TWOSTROKE_WITH_SERVE=1)
    target_include_directories(2stroke PRIVATE ${PROJECT_SOURCE_DIR}/src/cli)
    if(TWOSTROKE_ENABLE_GPU)
      target_link_libraries(2stroke PRIVATE twostroke_serve_folder twostroke_family_builtin twostroke_server twostroke_text twostroke_weights twostroke_vision)
    else()
      target_link_libraries(2stroke PRIVATE twostroke_serve_folder twostroke_family_builtin twostroke_server twostroke_text twostroke_weights twostroke_vision_image)
    endif()
    set_target_properties(2stroke PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
    install(TARGETS 2stroke RUNTIME DESTINATION bin)
  endif()
endif()
