cmake_minimum_required(VERSION 3.24)
project(tickrt LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(TICKRT_BUILD_GUI "Build the Dear ImGui application" ON)
if(APPLE)
  set(TICKRT_ACCELERATE_DEFAULT ON)
else()
  set(TICKRT_ACCELERATE_DEFAULT OFF)
endif()
option(TICKRT_USE_ACCELERATE "Use Apple Accelerate (cblas_sgemm) for matmul" ${TICKRT_ACCELERATE_DEFAULT})
if(TICKRT_USE_ACCELERATE AND NOT APPLE)
  message(FATAL_ERROR "TICKRT_USE_ACCELERATE requires macOS")
endif()

# Sanitizers apply to every target, dependencies included, so ASan sees all allocations.
add_compile_options($<$<CONFIG:Debug>:-fsanitize=address,undefined>
                    $<$<CONFIG:Debug>:-fno-sanitize-recover=undefined>
                    $<$<CONFIG:Debug>:-fno-omit-frame-pointer>)
add_link_options($<$<CONFIG:Debug>:-fsanitize=address,undefined>)

include(cmake/Dependencies.cmake)

# Warnings apply only to TickRT's own targets.
function(tickrt_target_warnings target)
  target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
endfunction()

# Every .cpp in these modules belongs to the core library, so tasks add files without editing this file.
file(GLOB_RECURSE TICKRT_CORE_SOURCES CONFIGURE_DEPENDS
  ${PROJECT_SOURCE_DIR}/util/*.cpp
  ${PROJECT_SOURCE_DIR}/sim/*.cpp
  ${PROJECT_SOURCE_DIR}/hw/*.cpp
  ${PROJECT_SOURCE_DIR}/runtime/*.cpp
  ${PROJECT_SOURCE_DIR}/kernels/*.cpp
  ${PROJECT_SOURCE_DIR}/trace/*.cpp
  ${PROJECT_SOURCE_DIR}/script/*.cpp
  ${PROJECT_SOURCE_DIR}/session/*.cpp)
add_library(tickrt_core STATIC ${TICKRT_CORE_SOURCES})
target_include_directories(tickrt_core PUBLIC ${PROJECT_SOURCE_DIR})
tickrt_target_warnings(tickrt_core)
if(TICKRT_USE_ACCELERATE)
  target_compile_definitions(tickrt_core PUBLIC TICKRT_HAVE_ACCELERATE ACCELERATE_NEW_LAPACK)
  target_link_libraries(tickrt_core PUBLIC "-framework Accelerate")
endif()

add_executable(tickrt_cli cli/main.cpp)
target_link_libraries(tickrt_cli PRIVATE tickrt_core)
tickrt_target_warnings(tickrt_cli)

enable_testing()
include(GoogleTest)

file(GLOB TICKRT_TEST_SOURCES CONFIGURE_DEPENDS ${PROJECT_SOURCE_DIR}/tests/*.cpp)
add_executable(tickrt_tests ${TICKRT_TEST_SOURCES})
target_link_libraries(tickrt_tests PRIVATE tickrt_core GTest::gtest_main nlohmann_json::nlohmann_json)
tickrt_target_warnings(tickrt_tests)
target_compile_definitions(tickrt_tests PRIVATE TICKRT_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
gtest_discover_tests(tickrt_tests PROPERTIES TIMEOUT 60)

add_executable(tickrt_example_hello examples/hello.cpp)
target_link_libraries(tickrt_example_hello PRIVATE tickrt_core)
tickrt_target_warnings(tickrt_example_hello)
add_test(NAME example_hello COMMAND tickrt_example_hello)
set_tests_properties(example_hello PROPERTIES TIMEOUT 60)

add_test(NAME cli_hello COMMAND tickrt_cli run ${CMAKE_SOURCE_DIR}/examples/hello.tks --trace ${CMAKE_BINARY_DIR}/hello_trace.json)
set_tests_properties(cli_hello PROPERTIES TIMEOUT 60)

if(TICKRT_BUILD_GUI)
  add_executable(tickrt_gui gui/main.cpp gui/fonts.cpp gui/app.cpp
    gui/panels/toolbar.cpp gui/panels/script_panel.cpp gui/panels/datapath_panel.cpp
    gui/panels/state_panels.cpp gui/panels/timeline_panel.cpp gui/panels/log_panel.cpp
    ${imgui_SOURCE_DIR}/misc/cpp/imgui_stdlib.cpp)
  target_compile_definitions(tickrt_gui PRIVATE TICKRT_EXAMPLES_DIR="${CMAKE_SOURCE_DIR}/examples")
  target_link_libraries(tickrt_gui PRIVATE tickrt_core tickrt_imgui)
  tickrt_target_warnings(tickrt_gui)
  add_test(NAME gui_smoke COMMAND tickrt_gui --frames 600 --script ${CMAKE_SOURCE_DIR}/examples/two_streams.tks --expect-checks-pass)
  set_tests_properties(gui_smoke PROPERTIES TIMEOUT 60)
endif()
