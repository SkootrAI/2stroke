# The scheduler (src/sched), the real engine over model::Model (src/engine/inkling2_engine.*), the serve
# binary (tools/2stroke-serve) and the engine tests (tests/engine). Included from the top-level
# CMakeLists.txt after src/model and src/server:
#   add_subdirectory(src/sched)

add_library(twostroke_sched STATIC scheduler.cpp)
target_link_libraries(twostroke_sched PUBLIC twostroke_engine)

foreach(h sched/scheduler.h core/device_error.h engine/warm_rows.h)
  string(REPLACE "/" "_" stem ${h})
  set(tu ${CMAKE_BINARY_DIR}/header_check/${stem}.cpp)
  file(WRITE ${tu}.in "#include \"${h}\"\n#include \"${h}\"  // include guard check\n")
  configure_file(${tu}.in ${tu} COPYONLY)
  target_sources(twostroke_header_check PRIVATE ${tu})
endforeach()

# Host tests: the scheduler on a fake model runner (no GPU).
add_executable(twostroke_tests_engine
  ${PROJECT_SOURCE_DIR}/tests/test_main.cpp
  ${PROJECT_SOURCE_DIR}/tests/engine/test_scheduler.cpp
  ${PROJECT_SOURCE_DIR}/tests/engine/test_prefix_cache.cpp
  ${PROJECT_SOURCE_DIR}/tests/engine/test_prefix_truncate.cpp
  ${PROJECT_SOURCE_DIR}/tests/engine/test_spec_sched.cpp
  ${PROJECT_SOURCE_DIR}/tests/engine/test_device_error.cpp
  ${PROJECT_SOURCE_DIR}/tests/engine/test_reasoning_sched.cpp
  ${PROJECT_SOURCE_DIR}/tests/engine/test_reply_format_sched.cpp
  ${PROJECT_SOURCE_DIR}/tests/engine/test_warm_rows.cpp)
target_include_directories(twostroke_tests_engine PRIVATE ${PROJECT_SOURCE_DIR}/tests)
target_link_libraries(twostroke_tests_engine PRIVATE twostroke_sched)
add_dependencies(tests twostroke_tests_engine)
add_test(NAME engine COMMAND twostroke_tests_engine)
set_tests_properties(engine PROPERTIES LABELS host)

if(TWOSTROKE_ENABLE_GPU AND TARGET twostroke_model)
  # GPU engine tests link twostroke_family_builtin (defined in src/family, added after src/sched) via src/serve/CMakeLists.txt.
endif()
