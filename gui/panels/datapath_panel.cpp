#include "gui/panels/panels.h"

#include <algorithm>
#include <cmath>
#include <format>

#include "session/views.h"

namespace tickrt::gui {
namespace {

constexpr ImU32 muted = IM_COL32(148, 161, 182, 255);
constexpr ImU32 amber = IM_COL32(244, 184, 77, 255);
constexpr ImU32 blue = IM_COL32(106, 185, 247, 255);
constexpr ImU32 idle = IM_COL32(53, 59, 70, 255);

void wire(ImVec2 a, ImVec2 b) {
  auto* draw = ImGui::GetWindowDrawList();
  draw->AddLine(a, b, muted, 1.5f);
  const float angle = std::atan2(b.y - a.y, b.x - a.x);
  const float size = ImGui::GetFontSize() * 0.4f;
  draw->AddTriangleFilled(b, {b.x - size * std::cos(angle - 0.5f), b.y - size * std::sin(angle - 0.5f)},
                          {b.x - size * std::cos(angle + 0.5f), b.y - size * std::sin(angle + 0.5f)}, muted);
}

void unit(const std::string& label, ImVec2 a, ImVec2 b, UnitState state) {
  auto* draw = ImGui::GetWindowDrawList();
  const bool busy = state == UnitState::Busy;
  ImU32 border = state == UnitState::Stalled ? IM_COL32(255, 99, 99, 255) : busy ? amber : muted;
  draw->AddRectFilled(a, b, busy ? IM_COL32(81, 63, 29, 255) : idle, 4);
  draw->AddRect(a, b, border, 4, 2.0f);
  const auto size = ImGui::CalcTextSize(label.c_str());
  draw->AddText({(a.x + b.x - size.x) / 2, (a.y + b.y - size.y) / 2},
                ImGui::GetColorU32(ImGuiCol_Text), label.c_str());
}

void dot(ImVec2 p, const PacketMarker& packet, ImVec2 caption, const std::string& label) {
  auto* draw = ImGui::GetWindowDrawList();
  const float r = ImGui::GetFontSize() * 0.29f;
  draw->AddCircleFilled(p, r + 1, IM_COL32(26, 29, 35, 255));
  draw->AddCircleFilled(p, r, blue);
  draw->AddText(caption, blue, label.c_str());
  if (ImGui::IsWindowHovered() && ImGui::IsMouseHoveringRect({p.x - r, p.y - r}, {p.x + r, p.y + r}))
    ImGui::SetTooltip("%s · task %llu", packet.name.c_str(), static_cast<unsigned long long>(packet.task_id));
}

}  // namespace

void drawDeviceFault(const SimSession& session) {
  const auto& regs = session.machine().devices().front().regs();
  if (regs.status != DeviceStatus::Halted) return;
  const char* error = "None";
  switch (regs.error) {
    case DeviceError::IllegalAddress: error = "Illegal address"; break;
    case DeviceError::IllegalKernel: error = "Illegal kernel"; break;
    case DeviceError::IllegalOpcode: error = "Illegal opcode"; break;
    case DeviceError::None: break;
  }
  ImGui::TextColored({1, 0.42f, 0.42f, 1}, "GPU halted · %s", error);
}

void drawDatapathPanel(const SimSession& session) {
  drawDeviceFault(session);
  const auto view = buildDatapathView(session.machine(), 0);
  const float em = ImGui::GetFontSize();
  const auto origin = ImGui::GetCursorScreenPos();
  const float width = std::max(ImGui::GetContentRegionAvail().x - 2, 27 * em);
  auto at = [&](float x, float y) { return ImVec2{origin.x + x * width + 1, origin.y + y * em}; };
  const float ring_y = 5.3f, row = 1.32f;
  const auto queued = std::ranges::count(view.packets, PacketMarker::Stage::InRing, &PacketMarker::stage);
  const float rings_end = ring_y + row * (view.rings.size() + queued);
  const float cp = rings_end + 1.4f, engine = cp + 4.7f, memory = engine + 3.1f;
  ImGui::Dummy({width + 2, (memory + 2) * em});
  auto* draw = ImGui::GetWindowDrawList();
  draw->AddText(at(0, 0), muted, "Host runtime");
  unit("Runtime API", at(0, 1.4f), at(0.29f, 3.3f), view.host_api);
  unit("Streams", at(0.36f, 1.4f), at(0.64f, 3.3f), UnitState::Idle);
  unit("Encoder", at(0.71f, 1.4f), at(1, 3.3f), view.encoder);
  wire(at(0.29f, 2.35f), at(0.36f, 2.35f));
  wire(at(0.64f, 2.35f), at(0.71f, 2.35f));
  wire(at(0.855f, 3.3f), at(0.855f, ring_y));
  draw->AddText(at(0, 3.9f), muted, "Ring buffers");
  float y = ring_y;
  for (const auto& ring : view.rings) {
    draw->AddText(at(0, y), muted, std::format("q{}", ring.queue).c_str());
    const float pitch = 0.72f / ring.capacity;
    for (uint32_t i = 0; i < ring.capacity; ++i) {
      const float x = 0.065f + i * pitch;
      draw->AddRectFilled(at(x, y + 0.1f), at(x + pitch * 0.85f, y + 0.95f),
                          ring.slot_task_ids[i] ? amber : idle);
    }
    draw->AddText(at(0.80f, y), muted, std::format("r{} w{}", ring.rptr, ring.wptr).c_str());
    const float slot_y = y + 0.52f;
    y += row;
    for (const auto& packet : view.packets) {
      if (packet.stage != PacketMarker::Stage::InRing || packet.lane != static_cast<int>(ring.queue)) continue;
      const auto slot = std::ranges::find(ring.slot_task_ids, packet.task_id) - ring.slot_task_ids.begin();
      const auto mark = at(0.065f + (slot + 0.5f) * pitch, slot_y);
      const auto label = std::format("[{}] {}", slot, packet.name);
      const float x = std::min(mark.x, at(1, y).x - ImGui::CalcTextSize(label.c_str()).x);
      dot(mark, packet, {x, at(0, y).y}, label);
      y += row;
    }
  }
  wire(at(0.5f, rings_end), at(0.5f, cp));
  draw->AddText(at(0, rings_end + 0.1f), muted, "GPU 0");
  unit("Command processor", at(0.29f, cp), at(0.71f, cp + 2), view.cp);
  const size_t engines = view.dma.size() + 1;
  auto engineX = [engines](size_t i) { return (i + 0.5f) / engines; };
  for (size_t i = 0; i < engines; ++i) {
    const float x = engineX(i);
    const float half = 0.45f / engines;
    wire(at(0.5f, cp + 2), at(x, engine));
    unit(i ? std::format("DMA {}", i - 1) : "Compute engine", at(x - half, engine),
         at(x + half, engine + 2), i ? view.dma[i - 1] : view.compute);
    wire(at(x, engine + 2), at(x, memory));
  }
  unit("Device memory", at(0, memory), at(1, memory + 1.9f), UnitState::Idle);
  for (const auto& packet : view.packets) {
    if (packet.stage == PacketMarker::Stage::InRing) continue;
    ImVec2 mark = at(0.31f, cp + 0.25f);
    if (packet.stage == PacketMarker::Stage::Executing) {
      const float x = engineX(packet.engine == EngineKind::Compute ? 0 : packet.lane + 1);
      mark = at(std::lerp(0.5f, x, packet.progress), std::lerp(cp + 2, engine, packet.progress));
    }
    dot(mark, packet, {mark.x + 0.3f * em, mark.y - em}, packet.name);
  }
}

}  // namespace tickrt::gui
