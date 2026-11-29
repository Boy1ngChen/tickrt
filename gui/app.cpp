#include "gui/app.h"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <system_error>

#include <imgui_internal.h>

#include "gui/panels/panels.h"

namespace tickrt::gui {
namespace {

void dockLayout() {
  const ImGuiID root = ImHashStr("TickRT workspace");
  const auto* viewport = ImGui::GetMainViewport();
  if (!ImGui::DockBuilderGetNode(root)) {
    ImGui::DockBuilderAddNode(root, ImGuiDockNodeFlags_DockSpace);
    ImGui::DockBuilderSetNodeSize(root, viewport->WorkSize);
    ImGuiID middle, bottom, right;
    auto split = [](ImGuiID parent, ImGuiDir dir, float fraction, ImGuiID& rest) {
      return ImGui::DockBuilderSplitNode(parent, dir, fraction, nullptr, &rest);
    };
    auto toolbar = split(root, ImGuiDir_Up, 0.09f, middle);
    bottom = split(middle, ImGuiDir_Down, 0.31f, middle);
    auto script = split(middle, ImGuiDir_Left, 0.26f, middle);
    right = split(middle, ImGuiDir_Right, 0.34f, middle);
    auto streams = split(right, ImGuiDir_Up, 0.31f, right);
    auto registers = split(right, ImGuiDir_Up, 0.60f, right);
    auto log = split(bottom, ImGuiDir_Right, 0.30f, bottom);
    ImGui::DockBuilderDockWindow("Toolbar", toolbar);
    ImGui::DockBuilderDockWindow("Script", script);
    ImGui::DockBuilderDockWindow("Datapath", middle);
    ImGui::DockBuilderDockWindow("Streams", streams);
    ImGui::DockBuilderDockWindow("Registers", registers);
    ImGui::DockBuilderDockWindow("Device memory", right);
    ImGui::DockBuilderDockWindow("Timeline", bottom);
    ImGui::DockBuilderDockWindow("Log", log);
    ImGui::DockBuilderFinish(root);
  }
  ImGui::DockSpaceOverViewport(root, viewport);
}

void panel(const char* title, auto draw) {
  if (ImGui::Begin(title, nullptr, ImGuiWindowFlags_HorizontalScrollbar)) draw();
  ImGui::End();
}

}  // namespace

App::App(Fonts fonts, std::string examples_dir) : fonts(fonts) {
  std::error_code error;
  for (const auto& file : std::filesystem::directory_iterator(examples_dir, error)) {
    if (file.is_regular_file() && file.path().extension() == ".tks") examples.push_back(file.path());
  }
  std::ranges::sort(examples);
}

bool App::loadFile(const std::string& path) {
  session.setRunning(false);
  std::error_code error;
  std::ifstream file(path);
  if (!file || !std::filesystem::is_regular_file(path, error)) {
    load_error = ScriptError{0, "Cannot open " + path};
    editing = true;
    return false;
  }
  editor.assign(std::istreambuf_iterator<char>(file), {});
  filename = std::filesystem::path(path).filename().string();
  return loadEditor();
}

bool App::loadEditor() {
  session.setRunning(false);
  load_error = session.loadScript(editor);
  editing = load_error.has_value();
  return !editing;
}

bool App::checksPassed() const {
  const auto* driver = session.script();
  return driver && driver->status() == HostStatus::Finished && !driver->error() &&
         !driver->checks().empty() && std::ranges::all_of(driver->checks(), &CheckResult::passed);
}

void App::frame() {
  session.frame(1u << (speed - 1));
  dockLayout();
  panel("Toolbar", [&] { drawToolbar(*this, session); });
  panel("Script", [&] { drawScriptPanel(*this, session); });
  panel("Datapath", [&] { drawDatapathPanel(session); });
  panel("Streams", [&] { drawStreamsPanel(session); });
  panel("Registers", [&] { drawRegistersPanel(session); });
  panel("Device memory", [&] { drawMemoryPanel(session); });
  panel("Timeline", [&] { drawTimelinePanel(session); });
  panel("Log", [&] {
    if (load_error) {
      ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1, 0.42f, 0.42f, 1));
      if (load_error->line) ImGui::Text("Parse error on line %d", load_error->line);
      ImGui::TextWrapped("%s", load_error->message.c_str());
      ImGui::PopStyleColor();
    }
    drawLogPanel(session);
  });
}

}  // namespace tickrt::gui
