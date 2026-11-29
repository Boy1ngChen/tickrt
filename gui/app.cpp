#include "gui/app.h"

#include <algorithm>
#include <system_error>
#include <utility>

#include <imgui_internal.h>

#include "gui/panels/panels.h"
#include "script/run.h"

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
    if (file.path().extension() == ".tks" && file.is_regular_file(error)) examples.push_back(file.path());
  }
  std::ranges::sort(examples);
}

bool App::loadFile(const std::string& path) {
  session.setRunning(false);
  cycle_budget = 0.0;
  step_check_cursor.reset();
  auto source = readScriptFile(path);
  if (!source) {
    load_error = ScriptError{0, "Cannot open " + path};
    editing = true;
    return false;
  }
  editor = std::move(*source);
  filename = std::filesystem::path(path).filename().string();
  return loadEditor();
}

bool App::loadEditor() {
  session.setRunning(false);
  cycle_budget = 0.0;
  step_check_cursor.reset();
  load_error = session.loadScript(editor);
  editing = load_error.has_value();
  return !editing;
}

void App::stepLine() {
  session.setRunning(false);
  const auto* driver = session.script();
  if (!driver) return;
  if (step_check_cursor) {
    if (*step_check_cursor + 1 < driver->checks().size()) {
      ++*step_check_cursor;
    } else {
      step_check_cursor.reset();
    }
    return;
  }
  const size_t before = driver->checks().size();
  session.stepLine();
  if (driver->checks().size() > before) step_check_cursor = before;
}

int App::highlightedLine() const {
  const auto* driver = session.script();
  if (!driver) return 0;
  if (step_check_cursor && *step_check_cursor < driver->checks().size())
    return driver->checks()[*step_check_cursor].line;
  return driver->currentLine().value_or(0);
}

size_t App::visibleChecks() const {
  const auto* driver = session.script();
  if (!driver) return 0;
  if (step_check_cursor && *step_check_cursor < driver->checks().size()) return *step_check_cursor + 1;
  return driver->checks().size();
}

bool App::checksPassed() const {
  if (load_error) return false;
  const auto* driver = session.script();
  if (!driver || driver->status() != HostStatus::Finished || driver->error() || driver->checks().empty())
    return false;
  return std::ranges::all_of(driver->checks(), &CheckResult::passed) &&
         std::ranges::all_of(session.machine().devices(), [](const Device& device) {
           return device.regs().status == DeviceStatus::Ok && device.regs().error == DeviceError::None;
         });
}

void App::frame() {
  if (session.mode() == RunMode::Running) {
    const int notch = std::clamp(speed, 1, 10);
    if (notch <= 9) {
      constexpr double kCyclesPerSec[] = {
          400.0, 1200.0, 3600.0, 10000.0, 30000.0, 100000.0, 300000.0, 1000000.0, 5000000.0};
      const double dt = std::clamp<double>(ImGui::GetIO().DeltaTime, 0.0, 0.1);
      cycle_budget += dt * kCyclesPerSec[notch - 1];
      const uint64_t whole = static_cast<uint64_t>(cycle_budget);
      if (whole > 0) {
        cycle_budget -= static_cast<double>(whole);
        session.frameCycles(whole);
      }
    } else {
      cycle_budget = 0.0;
      session.frame(512);
    }
  } else {
    cycle_budget = 0.0;
  }
  dockLayout();
  panel("Toolbar", [&] { drawToolbar(*this, session); });
  panel("Script", [&] { drawScriptPanel(*this, session); });
  panel("Datapath", [&] { drawDatapathPanel(session); });
  panel("Streams", [&] { drawStreamsPanel(session); });
  panel("Registers", [&] { drawRegistersPanel(session); });
  panel("Device memory", [&] { drawMemoryPanel(session); });
  panel("Timeline", [&] { drawTimelinePanel(session, timeline); });
  panel("Log", [&] {
    if (load_error) {
      ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1, 0.42f, 0.42f, 1));
      if (load_error->line) ImGui::Text("Parse error on line %d", load_error->line);
      ImGui::TextWrapped("%s", load_error->message.c_str());
      ImGui::PopStyleColor();
    }
    drawLogPanel(session, visibleChecks());
  });
}

}  // namespace tickrt::gui
