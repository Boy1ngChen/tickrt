#include "gui/panels/panels.h"

#include <algorithm>
#include <cmath>
#include <format>

#include "session/views.h"

namespace tickrt::gui {

void drawTimelinePanel(const SimSession& session, TimelineState& view) {
  const auto cycle = session.machine().cycle();
  const auto ghz = session.machine().config().device.clock_ghz;
  const auto dma_count = session.machine().devices().front().config().num_copy_engines;
  const auto lanes = buildTimeline(session.machine().trace(), cycle, dma_count);
  const double now = static_cast<double>(cycle);
  constexpr double kMinSpan = 1.0;
  constexpr double kMaxSpan = 1e12;
  double& span = view.span;
  double& start = view.start;
  bool& follow = view.follow;
  if (span < kMinSpan || !std::isfinite(span)) span = kMinSpan;
  if (start < 0.0 || !std::isfinite(start)) start = 0.0;

  auto zoomAt = [&](double factor, double anchor_frac, bool break_follow) {
    if (break_follow) follow = false;
    const double anchor_cycle = start + span * anchor_frac;
    span = std::clamp(span * factor, kMinSpan, kMaxSpan);
    if (!follow) start = std::max(0.0, anchor_cycle - span * anchor_frac);
  };

  ImGui::AlignTextToFramePadding();
  ImGui::TextUnformatted("Follow");
  ImGui::SameLine(0, 6);
  ImGui::Checkbox("##follow", &follow);
  ImGui::SameLine(0, 12);
  if (ImGui::Button("-")) zoomAt(1.5, 0.5, false);
  if (ImGui::IsItemHovered()) ImGui::SetTooltip("Zoom out (wider cycle window)");
  ImGui::SameLine(0, 4);
  if (ImGui::Button("+")) zoomAt(1.0 / 1.5, 0.5, false);
  if (ImGui::IsItemHovered()) ImGui::SetTooltip("Zoom in (narrower cycle window)");
  ImGui::SameLine(0, 6);
  uint64_t content_end = cycle;
  bool has_bars = false;
  for (const auto& lane : lanes) {
    for (const auto& bar : lane.bars) {
      has_bars = true;
      content_end = std::max(content_end, bar.end);
    }
  }
  const bool can_fit = cycle > 0 || has_bars;
  ImGui::BeginDisabled(!can_fit);
  if (ImGui::Button("Fit")) {
    follow = false;
    start = 0.0;
    span = std::clamp(static_cast<double>(content_end) * 1.08, kMinSpan, kMaxSpan);
  }
  ImGui::EndDisabled();
  if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
    ImGui::SetTooltip(can_fit ? "Fit the full run [0, now] into view" : "Run the simulation first to fit the timeline");
  ImGui::SameLine(0, 12);
  ImGui::TextUnformatted("Window");
  ImGui::SameLine(0, 6);
  ImGui::SetNextItemWidth(ImGui::GetFontSize() * 5.2f);
  double input_span = std::round(span);
  if (ImGui::InputDouble("##window_cycles", &input_span, 0.0, 0.0, "%.0f") && std::isfinite(input_span)) {
    const double next = std::clamp(input_span, kMinSpan, kMaxSpan);
    if (!follow) start = std::max(0.0, start + (span - next) * 0.5);
    span = next;
  }
  if (ImGui::IsItemHovered())
    ImGui::SetTooltip("Visible window width in cycles (type a number and press Enter)");
  ImGui::SameLine(0, 6);
  ImGui::TextDisabled("cycles (%.1f µs) · Drag to pan · Scroll to zoom", span / (1000.0 * ghz));

  if (follow) start = std::max(0.0, now - span * 0.85);
  const auto origin = ImGui::GetCursorScreenPos();
  const float em = ImGui::GetFontSize();
  const float row = em * 1.45f;
  const float left = origin.x + 7.5f * em;
  const float width = std::max(ImGui::GetContentRegionAvail().x - (left - origin.x), 4 * em);
  const float top = origin.y + row;
  const float bottom = top + row * lanes.size();
  const auto mouse = ImGui::GetMousePos();
  ImGui::InvisibleButton("##time axis", {left + width - origin.x, bottom - origin.y});
  const bool over_axis = mouse.x >= left;
  if (ImGui::IsItemActive() && ImGui::IsMouseDragging(ImGuiMouseButton_Left)) {
    const float dx = ImGui::GetIO().MouseDelta.x;
    if (dx != 0.0f) {
      follow = false;
      start = std::max(0.0, start - static_cast<double>(dx) * span / width);
    }
    ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
  } else if (ImGui::IsItemHovered() && over_axis) {
    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
  }
  if (ImGui::SetItemKeyOwner(ImGuiKey_MouseWheelY) && over_axis) {
    const float wheel = ImGui::GetIO().MouseWheel;
    if (wheel) zoomAt(std::pow(0.8, wheel), (mouse.x - left) / width, true);
  }
  if (follow) start = std::max(0.0, now - span * 0.85);
  auto x = [&](double t) { return left + static_cast<float>((t - start) / span) * width; };
  auto* draw = ImGui::GetWindowDrawList();
  const ImU32 ink = ImGui::GetColorU32(ImGuiCol_Text);
  draw->AddText({origin.x, origin.y}, ImGui::GetColorU32(ImGuiCol_TextDisabled), "Cycles");
  auto drawTick = [&](double t) {
    const auto label = std::format("{:.0f}", t);
    const float label_x = std::min(x(t), left + width - ImGui::CalcTextSize(label.c_str()).x);
    draw->AddText({label_x, origin.y}, ink, label.c_str());
  };
  if (span <= 4.0) {
    for (double t = std::ceil(start); t <= start + span; t += 1.0) drawTick(t);
  } else {
    for (int tick = 0; tick <= 4; ++tick) drawTick(start + span * tick / 4);
  }
  constexpr ImU32 colors[] = {IM_COL32(148, 137, 202, 255), IM_COL32(80, 179, 166, 255),
                              IM_COL32(236, 180, 97, 255), IM_COL32(119, 169, 220, 255)};
  for (size_t i = 0; i < lanes.size(); ++i) {
    const auto& lane = lanes[i];
    const float y = top + i * row;
    draw->AddText({origin.x, y}, ink, lane.name.c_str());
    draw->AddRectFilled({left, y}, {left + width, y + row - 3}, IM_COL32(45, 50, 60, 255), 3);
    for (const auto& bar : lane.bars) {
      if (bar.end < start || bar.begin > start + span) continue;
      const ImVec2 a{std::clamp(x(bar.begin), left, left + width - 1), y + 1};
      const ImVec2 b{std::clamp(x(bar.end), a.x + 1, left + width), y + row - 4};
      const auto color = bar.stream_id < 0 ? IM_COL32(143, 150, 161, 255) : colors[bar.stream_id % 4];
      draw->AddRectFilled(a, b, color, 2);
      if (ImGui::CalcTextSize(bar.name.c_str()).x + 6 < b.x - a.x)
        draw->AddText({a.x + 3, a.y}, IM_COL32(24, 26, 30, 255), bar.name.c_str());
      if (ImGui::IsItemHovered() && ImGui::IsMouseHoveringRect(a, b))
        ImGui::SetTooltip("%s\nStart %llu · End %llu%s", bar.name.c_str(),
                          static_cast<unsigned long long>(bar.begin), static_cast<unsigned long long>(bar.end),
                          bar.interrupted ? " (interrupted)" : bar.open ? " (active)" : "");
    }
  }
  if (now >= start && now <= start + span)
    draw->AddLine({x(now), top - 2}, {x(now), bottom}, IM_COL32(255, 109, 109, 255), 2);
}

}  // namespace tickrt::gui
