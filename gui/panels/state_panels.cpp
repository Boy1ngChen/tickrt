#include "gui/panels/panels.h"

#include <algorithm>
#include <format>

#include "session/views.h"

namespace tickrt::gui {
namespace {

void chip(const TaskChip& task) {
  const auto text = ImGui::CalcTextSize(task.name.c_str());
  const auto pad = ImGui::GetStyle().FramePadding;
  const ImVec2 size{text.x + pad.x * 2, text.y + pad.y};
  const float right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
  if (ImGui::GetItemRectMax().x + ImGui::GetStyle().ItemSpacing.x + size.x <= right)
    ImGui::SameLine();
  const ImVec2 p = ImGui::GetCursorScreenPos();
  ImGui::Dummy(size);
  auto* draw = ImGui::GetWindowDrawList();
  const ImU32 bg = task.completed ? IM_COL32(38, 96, 65, 255) :
                   task.executing ? IM_COL32(120, 84, 30, 255) : IM_COL32(63, 69, 81, 255);
  draw->AddRectFilled(p, {p.x + size.x, p.y + size.y}, bg, 4);
  draw->AddText({p.x + pad.x, p.y + pad.y * 0.5f}, ImGui::GetColorU32(ImGuiCol_Text), task.name.c_str());
  if (ImGui::IsItemHovered())
    ImGui::SetTooltip("Task %llu · %s", static_cast<unsigned long long>(task.task_id),
                      task.completed ? "Done" : task.executing ? "Executing" : "Queued");
}

}  // namespace

void drawStreamsPanel(const SimSession& session) {
  for (const auto& stream : buildStreamRows(session.machine(), session.script())) {
    ImGui::Text("%s → q%u", stream.name.c_str(), stream.queue);
    if (stream.tasks.empty()) {
      ImGui::SameLine();
      ImGui::TextDisabled("Idle");
    }
    for (const auto& task : stream.tasks) chip(task);
  }
}

void drawRegistersPanel(const SimSession& session) {
  const auto& machine = session.machine();
  const auto& regs = machine.devices().front().regs();
  if (regs.status == DeviceStatus::Ok) ImGui::TextUnformatted("Status OK · Error none");
  else drawDeviceFault(session);
  if (ImGui::BeginTable("Queue registers", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerH)) {
    for (auto name : {"Queue", "Doorbell", "Rptr", "Fence"}) ImGui::TableSetupColumn(name);
    ImGui::TableHeadersRow();
    for (size_t i = 0; i < regs.rptr.size(); ++i) {
      ImGui::TableNextColumn();
      ImGui::Text("q%zu", i);
      for (auto value : {regs.doorbell[i], regs.rptr[i], regs.fence[i]}) {
        ImGui::TableNextColumn();
        ImGui::Text("%llu", static_cast<unsigned long long>(value));
      }
    }
    ImGui::EndTable();
  }
  const auto& slots = machine.runtime().semSlots(0);
  for (size_t i = 0; i < regs.semaphore.size(); ++i) {
    if (regs.semaphore[i] || slots[i].owner_event || slots[i].issued)
      ImGui::Text("sem[%zu] = %llu @ cycle %llu", i, static_cast<unsigned long long>(regs.semaphore[i]),
                  static_cast<unsigned long long>(regs.sem_timestamp[i]));
  }
}

void drawMemoryPanel(const SimSession& session) {
  const auto blocks = buildMemoryMap(session.machine(), 0);
  const auto total = session.machine().config().device.device_memory_bytes;
  uint64_t used = 0;
  for (const auto& block : blocks) {
    if (block.used) used += block.size;
  }
  ImGui::Text("%.1f KiB used / %.1f MiB", used / 1024.0, total / 1048576.0);
  if (blocks.empty()) return;
  const auto p = ImGui::GetCursorScreenPos();
  const float width = std::max(1.0f, ImGui::GetContentRegionAvail().x);
  const float height = ImGui::GetFrameHeight();
  const float minimum = std::min(3.0f, width / blocks.size());
  const float proportional = width - minimum * blocks.size();
  ImGui::Dummy({width, height});
  auto* draw = ImGui::GetWindowDrawList();
  constexpr ImU32 colors[] = {IM_COL32(144, 127, 209, 255), IM_COL32(62, 166, 150, 255),
                              IM_COL32(92, 150, 201, 255)};
  float x = p.x;
  for (size_t i = 0; i < blocks.size(); ++i) {
    const auto& block = blocks[i];
    const float end = x + minimum + proportional * (static_cast<double>(block.size) / total);
    const ImVec2 a{x, p.y}, b{end, p.y + height};
    const char* label = !block.used ? "Free" : block.label.empty() ? "Allocated" : block.label.c_str();
    draw->AddRectFilled(a, b, block.used ? colors[i % 3] : IM_COL32(61, 66, 76, 255));
    if (end - x > ImGui::CalcTextSize(label).x + 8)
      draw->AddText({x + 4, p.y + ImGui::GetStyle().FramePadding.y}, ImGui::GetColorU32(ImGuiCol_Text), label);
    if (ImGui::IsWindowHovered() && ImGui::IsMouseHoveringRect(a, b))
      ImGui::SetTooltip("%s\nOffset 0x%llx\nSize %llu B", label, static_cast<unsigned long long>(block.offset),
                        static_cast<unsigned long long>(block.size));
    x = end;
  }
  for (const auto& block : blocks) {
    if (block.used)
      ImGui::TextUnformatted(std::format("{} · {:#x} · {} B", block.label, block.offset, block.size).c_str());
  }
}

}  // namespace tickrt::gui
