#include "gui/panels/panels.h"

#include <string>

namespace tickrt::gui {
namespace {

std::string grouped(uint64_t cycle) {
  auto digits = std::to_string(cycle);
  for (size_t pos = digits.size(); pos > 3; pos -= 3) digits.insert(pos - 3, ",");
  return digits;
}

}  // namespace

void drawToolbar(App& app, SimSession& session) {
  const bool running = session.mode() == RunMode::Running;
  ImGui::BeginDisabled(!session.script() || app.editing);
  if (ImGui::Button(running ? "Pause" : "Run")) {
    app.step_check_cursor.reset();
    session.setRunning(!running);
  }
  auto control = [&](const char* label, void (SimSession::*action)()) {
    ImGui::SameLine();
    if (ImGui::Button(label)) {
      app.step_check_cursor.reset();
      session.setRunning(false);
      (session.*action)();
    }
  };
  control("Step", &SimSession::stepCycle);
  control("Next event", &SimSession::stepEvent);
  ImGui::SameLine();
  if (ImGui::Button("Next line")) app.stepLine();
  control("Step back", &SimSession::rewindCycle);
  control("Prev event", &SimSession::rewindEvent);
  control("Reset", &SimSession::reset);
  ImGui::EndDisabled();
  ImGui::SameLine();
  ImGui::SetNextItemWidth(ImGui::GetFontSize() * 4);
  ImGui::SliderInt("Speed", &app.speed, 1, 10, "%d", ImGuiSliderFlags_AlwaysClamp);
  ImGui::SameLine();
  bool fast = session.fastMode();
  if (ImGui::Checkbox("Fast mode", &fast)) session.setFastMode(fast);
  ImGui::SameLine();
  ImGui::SetNextItemWidth(ImGui::GetFontSize() * 10);
  if (ImGui::BeginCombo("##example", app.filename.empty() ? "Select example" : app.filename.c_str())) {
    for (const auto& path : app.examples) {
      const auto name = path.filename().string();
      if (ImGui::Selectable(name.c_str(), name == app.filename)) app.loadFile(path.string());
    }
    ImGui::EndCombo();
  }
  ImGui::SameLine();
  const auto cycle = session.machine().cycle();
  const auto ghz = session.machine().config().device.clock_ghz;
  ImGui::Text("Cycle %s (%.1f µs)", grouped(cycle).c_str(), cycle / (1000.0 * ghz));
}

}  // namespace tickrt::gui
