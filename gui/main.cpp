// TickRT GUI entry point: a Dear ImGui docking shell on GLFW + OpenGL 3.2 core.

#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>

#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>

#include <GLFW/glfw3.h>

#include "gui/app.h"

namespace {

struct Options {
  std::optional<long> frames;
  std::optional<std::string> script;
  bool expect_checks = false;
};

// Returns the exit code on failure; nullopt when parsing succeeded.
std::optional<int> parseArgs(int argc, char** argv, Options& out) {
  for (int i = 1; i < argc; ++i) {
    std::string_view arg = argv[i];
    if (arg == "--expect-checks-pass") {
      out.expect_checks = true;
    } else if (arg == "--frames" || arg == "--script") {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", argv[i]);
        return 2;
      }
      const char* value = argv[++i];
      if (arg == "--script") {
        out.script = value;
        continue;
      }
      char* end = nullptr;
      long n = std::strtol(value, &end, 10);
      if (end == value || *end != '\0' || n <= 0) {
        std::fprintf(stderr, "invalid value for --frames: %s\n", value);
        return 2;
      }
      out.frames = n;
    } else {
      std::fprintf(stderr, "unknown argument: %s\n", argv[i]);
      return 2;
    }
  }
  return std::nullopt;
}

void glfwErrorCallback(int error, const char* description) {
  std::fprintf(stderr, "GLFW error %d: %s\n", error, description);
}

}  // namespace

int main(int argc, char** argv) {
  Options options;
  if (auto code = parseArgs(argc, argv, options)) return *code;

  glfwSetErrorCallback(glfwErrorCallback);
  if (!glfwInit()) return 1;

  // GL 3.2 core, forward compatible: the newest profile macOS offers.
  glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
  glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 2);
  glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
  glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);
  const char* glsl_version = "#version 150";

  float scale = ImGui_ImplGlfw_GetContentScaleForMonitor(glfwGetPrimaryMonitor());
  GLFWwindow* window = glfwCreateWindow(static_cast<int>(1280 * scale), static_cast<int>(800 * scale),
                                        "TickRT", nullptr, nullptr);
  if (window == nullptr) {
    glfwTerminate();
    return 1;
  }
  glfwMakeContextCurrent(window);
  glfwSwapInterval(options.frames ? 0 : 1);  // smoke runs should not wait for vsync

  IMGUI_CHECKVERSION();
  ImGui::CreateContext();
  ImGuiIO& io = ImGui::GetIO();
  io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_DockingEnable;
  if (options.frames) io.IniFilename = nullptr;  // smoke runs neither read nor write imgui.ini

  ImGui::StyleColorsDark();
  ImGuiStyle& style = ImGui::GetStyle();
  style.ScaleAllSizes(scale);
  style.FontScaleDpi = scale;

  ImGui_ImplGlfw_InitForOpenGL(window, true);
  ImGui_ImplOpenGL3_Init(glsl_version);
  const tickrt::gui::Fonts fonts = tickrt::gui::loadFonts(io);

  tickrt::gui::App app(fonts, TICKRT_EXAMPLES_DIR);
  int result = 0;
  if (options.script) {
    if (app.loadFile(*options.script)) {
      app.session.setRunning(true);
    } else {
      std::fprintf(stderr, "%s: line %d: %s\n", options.script->c_str(),
                   app.load_error->line, app.load_error->message.c_str());
      if (options.expect_checks) result = 3;
    }
  }
  if (options.expect_checks) app.speed = 10;

  long frames_rendered = 0;
  while (result == 0 && !glfwWindowShouldClose(window)) {
    if (options.frames && frames_rendered >= *options.frames) break;
    glfwPollEvents();

    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();

    app.frame();

    ImGui::Render();
    int width = 0, height = 0;
    glfwGetFramebufferSize(window, &width, &height);
    glViewport(0, 0, width, height);
    glClearColor(0.1f, 0.1f, 0.12f, 1.f);
    glClear(GL_COLOR_BUFFER_BIT);
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
    glfwSwapBuffers(window);
    ++frames_rendered;
  }

  ImGui_ImplOpenGL3_Shutdown();
  ImGui_ImplGlfw_Shutdown();
  ImGui::DestroyContext();
  glfwDestroyWindow(window);
  glfwTerminate();
  if (result == 0 && options.expect_checks) {
    if (app.load_error) return 3;
    if (!app.checksPassed()) return 1;
  }
  return result;
}
