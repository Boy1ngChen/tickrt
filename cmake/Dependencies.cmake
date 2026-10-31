# Third-party dependencies, fetched from GitHub at pinned tags on first configure.
include(FetchContent)

FetchContent_Declare(googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG v1.17.0
  GIT_SHALLOW TRUE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)

# Tests only: parses exported Perfetto JSON.
FetchContent_Declare(nlohmann_json
  GIT_REPOSITORY https://github.com/nlohmann/json.git
  GIT_TAG v3.11.3
  GIT_SHALLOW TRUE)
set(JSON_BuildTests OFF CACHE BOOL "" FORCE)
set(JSON_Install OFF CACHE BOOL "" FORCE)

FetchContent_MakeAvailable(googletest nlohmann_json)

# Treat third-party headers as system headers so our -Wall -Wextra -Wpedantic does not flag them.
# (The SYSTEM keyword of FetchContent_Declare needs CMake 3.25; the minimum here is 3.24.)
function(tickrt_mark_system_includes)
  foreach(target IN LISTS ARGN)
    get_target_property(dirs ${target} INTERFACE_INCLUDE_DIRECTORIES)
    if(dirs)
      set_target_properties(${target} PROPERTIES INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${dirs}")
    endif()
  endforeach()
endfunction()
tickrt_mark_system_includes(gtest gtest_main nlohmann_json)

# clang 21 warns about char8_t conversions inside googletest's own sources.
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag(-Wno-character-conversion TICKRT_HAS_WNO_CHARACTER_CONVERSION)
if(TICKRT_HAS_WNO_CHARACTER_CONVERSION)
  target_compile_options(gtest PRIVATE -Wno-character-conversion)
endif()

if(TICKRT_BUILD_GUI)
  FetchContent_Declare(glfw
    GIT_REPOSITORY https://github.com/glfw/glfw.git
    GIT_TAG 3.4
    GIT_SHALLOW TRUE)
  set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
  set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)

  FetchContent_Declare(imgui
    GIT_REPOSITORY https://github.com/ocornut/imgui.git
    GIT_TAG v1.92.9b-docking
    GIT_SHALLOW TRUE)

  FetchContent_MakeAvailable(glfw imgui)
  tickrt_mark_system_includes(glfw)
  target_compile_options(glfw PRIVATE -Wno-deprecated-declarations)
  find_package(OpenGL REQUIRED)

  # Dear ImGui ships no CMake project; build the core plus the GLFW and OpenGL3 backends here.
  add_library(tickrt_imgui STATIC
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_demo.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp)
  target_include_directories(tickrt_imgui SYSTEM PUBLIC
    ${imgui_SOURCE_DIR}
    ${imgui_SOURCE_DIR}/backends)
  target_compile_definitions(tickrt_imgui PUBLIC GL_SILENCE_DEPRECATION)
  target_link_libraries(tickrt_imgui PUBLIC glfw OpenGL::GL)
endif()
