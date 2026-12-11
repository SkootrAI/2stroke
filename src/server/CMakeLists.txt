# The OpenAI-compatible HTTP server (included from the top-level CMakeLists.txt).
set(TS_ROOT ${PROJECT_SOURCE_DIR})

option(TWOSTROKE_FUZZ "Build libFuzzer targets for the HTTP and JSON parsers (clang; use with ASan/UBSan)" OFF)

add_library(twostroke_server STATIC
  json.cpp
  http.cpp
  http_server.cpp
  media.cpp
  metrics.cpp
  openai.cpp
  debug_log.cpp
  api_server.cpp)
# Uses the text/vision interfaces (text/chat.h, text/tokenizer.h, vision/image.h) without linking
# their implementation: the final binary links either the real text/vision libraries or the test
# stubs in tests/support/stub_text.cpp.
target_link_libraries(twostroke_server PUBLIC twostroke_engine)

# Each server header compiles on its own.
set(TS_SERVER_HEADER_TUS "")
foreach(h json.h http.h http_server.h media.h metrics.h openai.h api_server.h)
  string(REPLACE "." "_" stem ${h})
  set(tu ${CMAKE_CURRENT_BINARY_DIR}/header_check/server_${stem}.cpp)
  file(WRITE ${tu}.in "#include \"server/${h}\"\n#include \"server/${h}\"  // include guard check\n")
  configure_file(${tu}.in ${tu} COPYONLY)
  list(APPEND TS_SERVER_HEADER_TUS ${tu})
endforeach()
add_library(twostroke_server_header_check OBJECT ${TS_SERVER_HEADER_TUS})
target_link_libraries(twostroke_server_header_check PRIVATE twostroke_options)
add_dependencies(tests twostroke_server_header_check)

# Stand-ins for the text/vision modules (tests and the mock server only).
add_library(twostroke_stub_vision STATIC ${TS_ROOT}/tests/support/stub_vision.cpp)
target_link_libraries(twostroke_stub_vision PUBLIC twostroke_core)
add_library(twostroke_stub_text STATIC ${TS_ROOT}/tests/support/stub_text.cpp)
target_include_directories(twostroke_stub_text PUBLIC ${TS_ROOT}/tests)
target_link_libraries(twostroke_stub_text PUBLIC twostroke_server twostroke_stub_vision)

add_executable(twostroke_tests_server
  ${TS_ROOT}/tests/test_main.cpp
  ${TS_ROOT}/tests/support/http_client.cpp
  ${TS_ROOT}/tests/test_json.cpp
  ${TS_ROOT}/tests/test_http.cpp
  ${TS_ROOT}/tests/test_openai.cpp
  ${TS_ROOT}/tests/test_api_server.cpp
  ${TS_ROOT}/tests/test_api_tenant.cpp
  ${TS_ROOT}/tests/test_api_chat_format.cpp)
target_link_libraries(twostroke_tests_server PRIVATE twostroke_stub_text)
add_dependencies(tests twostroke_tests_server)
add_test(NAME server COMMAND twostroke_tests_server)
set_tests_properties(server PROPERTIES LABELS host)

# The server on the real text module (tokenizer, chat template, response parser, stop strings):
# needs the model's tokenizer.json (TWOSTROKE_MODEL_DIR, default /srv/models/inkling2-mini-hf)
# and skips without it.
if(TARGET twostroke_text)
  add_executable(twostroke_tests_server_text
    ${TS_ROOT}/tests/test_main.cpp
    ${TS_ROOT}/tests/support/http_client.cpp
    ${TS_ROOT}/tests/test_api_server_text.cpp)
  target_include_directories(twostroke_tests_server_text PRIVATE ${TS_ROOT}/tests)
  target_link_libraries(twostroke_tests_server_text PRIVATE twostroke_server twostroke_text twostroke_stub_vision)
  add_dependencies(tests twostroke_tests_server_text)
  add_test(NAME server_text COMMAND twostroke_tests_server_text)
  set_tests_properties(server_text PROPERTIES LABELS host)
endif()

# Development server: MockEngine + the stub tokenizer/chat, for curl and client work.
if(TWOSTROKE_BUILD_DEV_TOOLS)
  add_executable(2stroke-mock-server ${TS_ROOT}/tools/2stroke-mock-server/main.cpp)
  target_link_libraries(2stroke-mock-server PRIVATE twostroke_stub_text)
endif()

foreach(target http json openai)
  add_executable(twostroke_fuzz_${target}_replay ${TS_ROOT}/fuzz/fuzz_${target}.cpp ${TS_ROOT}/fuzz/replay_main.cpp)
  target_link_libraries(twostroke_fuzz_${target}_replay PRIVATE twostroke_server)
  add_dependencies(tests twostroke_fuzz_${target}_replay)
  if(EXISTS ${TS_ROOT}/fuzz/regressions/${target})
    add_test(NAME fuzz_${target}_replay COMMAND twostroke_fuzz_${target}_replay 5000 1 ${TS_ROOT}/fuzz/corpus/${target} ${TS_ROOT}/fuzz/regressions/${target})
  else()
    add_test(NAME fuzz_${target}_replay COMMAND twostroke_fuzz_${target}_replay 5000 1 ${TS_ROOT}/fuzz/corpus/${target})
  endif()
  set_tests_properties(fuzz_${target}_replay PROPERTIES LABELS host)
endforeach()

if(TWOSTROKE_FUZZ)
  foreach(target http json openai)
    add_executable(fuzz_${target} ${TS_ROOT}/fuzz/fuzz_${target}.cpp json.cpp http.cpp media.cpp openai.cpp)
    target_link_libraries(fuzz_${target} PRIVATE twostroke_engine)
    target_compile_options(fuzz_${target} PRIVATE -fsanitize=fuzzer)
    target_link_options(fuzz_${target} PRIVATE -fsanitize=fuzzer)
  endforeach()
endif()
