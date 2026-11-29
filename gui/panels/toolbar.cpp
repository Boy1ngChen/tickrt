#include "gui/panels/panels.h"

#include <string>

namespace tickrt::gui {
namespace {

std::string grouped(uint64_t cycle) {
  auto digits = std::to_string(cycle);
  for (size_t pos = digits.size(); pos > 3; pos -= 3) digits.insert(pos - 3, ",");
  return digits;
}

const char* speedFormat(int speed) {
  switch (speed) {
    case 1: return "400 cyc/s";
    case 2: return "1.2k cyc/s";
    case 3: return "3.6k cyc/s";
    case 4: return "10k cyc/s";
    case 5: return "30k cyc/s";
    case 6: return "100k cyc/s";
    case 7: return "300k cyc/s";
    case 8: return "1M cyc/s";
    case 9: return "5M cyc/s";
    default: return "Max";
  }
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
  ImGui::SameLine(0, 12);
  ImGui::AlignTextToFramePadding();
  ImGui::TextUnformatted("Speed");
  ImGui::SameLine(0, 6);
  ImGui::SetNextItemWidth(ImGui::GetFontSize() * 6.8f);
  ImGui::SliderInt("##speed", &app.speed, 1, 10, speedFormat(app.speed), ImGuiSliderFlags_AlwaysClamp);
  if (ImGui::IsItemHovered())
    ImGui::SetTooltip("Playback speed in simulated cycles/sec (Max runs up to 512 events per frame)");
  ImGui::SameLine(0, 14);
  ImGui::TextUnformatted("Fast mode");
  ImGui::SameLine(0, 6);
  bool fast = session.fastMode();
  if (ImGui::Checkbox("##fast_mode", &fast)) session.setFastMode(fast);
  if (ImGui::IsItemHovered())
    ImGui::SetTooltip("Skip periodic snapshots for faster execution (rewinding replays from an earlier checkpoint)");
  ImGui::SameLine(0, 14);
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
