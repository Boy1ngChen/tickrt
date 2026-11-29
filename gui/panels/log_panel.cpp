#include "gui/panels/panels.h"

#include <algorithm>
#include <format>

namespace tickrt::gui {
namespace {

const char* component(TraceComp comp) {
  switch (comp) {
    case TraceComp::HostApi: return "Host API";
    case TraceComp::HostIrq: return "Host IRQ";
    case TraceComp::Mmio: return "MMIO";
    case TraceComp::Ring: return "Ring";
    case TraceComp::Alloc: return "Allocator";
    case TraceComp::CommandProcessor: return "CP";
    case TraceComp::Compute: return "Compute";
    case TraceComp::Dma: return "DMA";
    case TraceComp::Regs: return "Registers";
  }
  return "Unknown";
}

}  // namespace

void drawLogPanel(const SimSession& session, std::optional<size_t> max_checks) {
  drawDeviceFault(session);
  if (const auto* driver = session.script()) {
    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1, 0.42f, 0.42f, 1));
    if (const auto& error = driver->error())
      ImGui::TextWrapped("Runtime error on line %d: %s", error->line, error->message.c_str());
    const size_t limit = std::min(driver->checks().size(), max_checks.value_or(driver->checks().size()));
    for (size_t i = 0; i < limit; ++i) {
      const auto& check = driver->checks()[i];
      if (!check.passed) ImGui::TextWrapped("Check on line %d: %s", check.line, check.message.c_str());
    }
    ImGui::PopStyleColor();
  }
  const auto& events = session.machine().trace().events();
  const auto count = std::min<size_t>(events.size(), 200);
  for (size_t i = 0; i < count; ++i) {
    const auto& e = events[events.size() - 1 - i];
    const char* phase = e.kind == TraceKind::Begin ? "begin " : e.kind == TraceKind::End ? "end " : "";
    ImGui::TextUnformatted(std::format("{}  {}  {}{}", e.cycle, component(e.comp), phase, e.name).c_str());
    if (ImGui::IsItemHovered() && !e.detail.empty()) ImGui::SetTooltip("%s", e.detail.c_str());
  }
}

}  // namespace tickrt::gui
