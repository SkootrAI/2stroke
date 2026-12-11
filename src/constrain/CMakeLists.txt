# Structured output: JSON mode, JSON-schema constrained decoding, forced tool calls (host only).
set(TS_ROOT ${PROJECT_SOURCE_DIR})

add_library(twostroke_constrain STATIC
  vocab.cpp
  regex.cpp
  schema.cpp
  machine.cpp
  matcher.cpp)
# ts::json (server/json.h) parses schemas; Vocabulary::from_tokenizer uses only the virtual
# text::Tokenizer interface, so the text module is not linked here.
target_link_libraries(twostroke_constrain PUBLIC twostroke_server twostroke_core)

set(TS_CONSTRAIN_TESTS
  ${TS_ROOT}/tests/test_main.cpp
  ${TS_ROOT}/tests/constrain/test_util.cpp
  ${TS_ROOT}/tests/constrain/test_regex.cpp
  ${TS_ROOT}/tests/constrain/test_schema.cpp
  ${TS_ROOT}/tests/constrain/test_matcher.cpp
  ${TS_ROOT}/tests/constrain/test_framing.cpp)
if(TARGET twostroke_text)
  list(APPEND TS_CONSTRAIN_TESTS ${TS_ROOT}/tests/constrain/test_real_vocab.cpp)
endif()
add_executable(twostroke_tests_constrain ${TS_CONSTRAIN_TESTS})
target_link_libraries(twostroke_tests_constrain PRIVATE twostroke_constrain)
target_include_directories(twostroke_tests_constrain PRIVATE ${TS_ROOT}/tests)
if(TARGET twostroke_text)
  target_link_libraries(twostroke_tests_constrain PRIVATE twostroke_text ICU::uc ICU::i18n)
  target_compile_definitions(twostroke_tests_constrain PRIVATE TWOSTROKE_CONSTRAIN_REAL_VOCAB=1)
endif()
add_dependencies(tests twostroke_tests_constrain)
add_test(NAME constrain COMMAND twostroke_tests_constrain)
set_tests_properties(constrain PROPERTIES LABELS host)

# Per-step mask cost on the real vocabulary: 2stroke-constrain-bench [model_dir]
if(TARGET twostroke_text)
  add_executable(2stroke-constrain-bench ${TS_ROOT}/tests/constrain/bench_constrain.cpp
                                         ${TS_ROOT}/tests/constrain/test_util.cpp)
  target_link_libraries(2stroke-constrain-bench PRIVATE twostroke_constrain twostroke_text)
  target_include_directories(2stroke-constrain-bench PRIVATE ${TS_ROOT}/tests)
endif()

# libFuzzer target for schema / tool-call compilation and the Matcher (-DTWOSTROKE_FUZZ=ON, clang;
# use with ASan/UBSan). The constrain sources are compiled into the target for coverage.
if(TARGET ICU::uc)
  add_executable(twostroke_fuzz_schema_replay ${TS_ROOT}/fuzz/fuzz_schema.cpp ${TS_ROOT}/tests/constrain/test_util.cpp ${TS_ROOT}/fuzz/replay_main.cpp)
  target_include_directories(twostroke_fuzz_schema_replay PRIVATE ${TS_ROOT}/tests)
  target_link_libraries(twostroke_fuzz_schema_replay PRIVATE twostroke_constrain twostroke_server twostroke_core ICU::uc ICU::i18n)
  add_dependencies(tests twostroke_fuzz_schema_replay)
  add_test(NAME fuzz_schema_replay COMMAND twostroke_fuzz_schema_replay 2000 1 ${TS_ROOT}/fuzz/corpus/schema)
  set_tests_properties(fuzz_schema_replay PROPERTIES LABELS host)
endif()

if(TWOSTROKE_FUZZ AND TARGET ICU::uc)
  add_executable(fuzz_schema ${TS_ROOT}/fuzz/fuzz_schema.cpp ${TS_ROOT}/tests/constrain/test_util.cpp
                             vocab.cpp regex.cpp schema.cpp machine.cpp matcher.cpp)
  target_include_directories(fuzz_schema PRIVATE ${TS_ROOT}/tests)
  target_link_libraries(fuzz_schema PRIVATE twostroke_server twostroke_core ICU::uc ICU::i18n)
  target_compile_options(fuzz_schema PRIVATE -fsanitize=fuzzer)
  target_link_options(fuzz_schema PRIVATE -fsanitize=fuzzer)
endif()
