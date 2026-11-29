#include "gui/panels/panels.h"

#include <algorithm>
#include <string_view>

#include <misc/cpp/imgui_stdlib.h>

namespace tickrt::gui {
namespace {

constexpr ImVec4 red{1.0f, 0.42f, 0.42f, 1.0f};
constexpr ImVec4 green{0.40f, 0.84f, 0.58f, 1.0f};

void drawSourceText(std::string_view text) {
  constexpr size_t chunk = 1024;
  while (text.size() > chunk) {
    size_t bytes = chunk;
    // Keep each glyph intact when ImGui clips a chunk outside the window.
    while (bytes > chunk - 3 && (text[bytes] & 0xc0) == 0x80) --bytes;
    ImGui::TextUnformatted(text.data(), text.data() + bytes);
    ImGui::SameLine(0, 0);
    text.remove_prefix(bytes);
  }
  ImGui::TextUnformatted(text.data(), text.data() + text.size());
}

void drawEditor(App& app) {
  if (ImGui::Button("Load and run") && app.loadEditor()) app.session.setRunning(true);
  if (app.load_error) {
    ImGui::PushStyleColor(ImGuiCol_Text, red);
    if (app.load_error->line) ImGui::Text("Line %d", app.load_error->line);
    ImGui::TextWrapped("%s", app.load_error->message.c_str());
    ImGui::PopStyleColor();
  }
  ImGui::PushFont(app.fonts.mono, 0);
  ImGui::InputTextMultiline("##source", &app.editor, {-1, -1}, ImGuiInputTextFlags_AllowTabInput);
  ImGui::PopFont();
}

}  // namespace

void drawScriptPanel(App& app, SimSession& session) {
  if (app.editing) {
    drawEditor(app);
    return;
  }
  const auto& driver = *session.script();
  if (ImGui::Button("Edit")) {
    app.step_check_cursor.reset();
    session.setRunning(false);
    app.editing = true;
    return;
  }
  ImGui::SameLine();
  const bool stepping_checks = app.step_check_cursor && *app.step_check_cursor < driver.checks().size();
  const size_t visible_checks = stepping_checks ? *app.step_check_cursor + 1 : driver.checks().size();
  if (stepping_checks) {
    ImGui::TextUnformatted("Paused");
  } else {
    switch (driver.status()) {
      case HostStatus::Finished: ImGui::TextUnformatted("Finished"); break;
      case HostStatus::Failed: ImGui::TextColored(red, "Failed"); break;
      default: ImGui::TextUnformatted(session.mode() == RunMode::Running ? "Running" : "Paused");
    }
  }
  const auto& program = driver.program();
  const int current = app.highlightedLine();
  const Instruction* equivalent = nullptr;
  if (stepping_checks) {
    const auto it = std::ranges::find(program.instructions, current, &Instruction::line);
    if (it != program.instructions.end()) equivalent = &*it;
  } else if (current) {
    equivalent = &program.instructions[driver.pc()];
  }
  auto instruction = program.instructions.begin();
  size_t check_index = 0;
  const float list_height = std::max(ImGui::GetTextLineHeight() * 3, ImGui::GetContentRegionAvail().y * 0.73f);
  ImGui::PushFont(app.fonts.mono, 0);
  if (ImGui::BeginChild("Source lines", {0, list_height}, ImGuiChildFlags_Borders,
                        ImGuiWindowFlags_HorizontalScrollbar)) {
    auto* storage = ImGui::GetStateStorage();
    const bool moved = current != storage->GetInt(ImGui::GetID("Current line"));
    storage->SetInt(ImGui::GetID("Current line"), current);
    std::string_view source = session.source();
    for (int line = 1; !source.empty(); ++line) {
      const auto end = source.find('\n');
      const auto text = source.substr(0, end);
      const Instruction* ins = nullptr;
      if (instruction != program.instructions.end() && instruction->line == line) ins = &*instruction++;
      const CheckResult* result = nullptr;
      if (check_index < visible_checks && driver.checks()[check_index].line == line)
        result = &driver.checks()[check_index++];
      const bool failed = driver.error() && driver.error()->line == line;
      const char* mark = result ? (result->passed ? "✓" : "✗") : " ";
      ImGui::PushID(line);
      const auto start = ImGui::GetCursorPos();
      ImGui::Selectable("##line", line == current, ImGuiSelectableFlags_None, {0, ImGui::GetTextLineHeight()});
      const bool hovered = ImGui::IsItemHovered();
      if (line == current && moved) ImGui::SetScrollHereY(0.5f);
      if (ins && hovered) equivalent = ins;
      ImGui::SetCursorPos(start);
      ImGui::PushStyleColor(ImGuiCol_Text, failed || (result && !result->passed) ? red :
                            result ? green : ImGui::GetStyleColorVec4(ImGuiCol_Text));
      ImGui::Text("%3d %s", line, mark);
      ImGui::SameLine();
      drawSourceText(text);
      ImGui::PopStyleColor();
      if (failed) ImGui::TextColored(red, "      %s", driver.error()->message.c_str());
      if (result && !result->passed) ImGui::TextColored(red, "      %s", result->message.c_str());
      ImGui::PopID();
      if (end == std::string_view::npos) break;
      source.remove_prefix(end + 1);
    }
  }
  ImGui::EndChild();
  ImGui::PopFont();
  if (equivalent) {
    ImGui::TextDisabled("C++ equivalent of line %d", equivalent->line);
    ImGui::PushFont(app.fonts.mono, 0);
    ImGui::TextWrapped("%s", cppEquivalent(program, *equivalent).c_str());
    ImGui::PopFont();
  }
}

}  // namespace tickrt::gui
