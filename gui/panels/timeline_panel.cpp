#include "gui/panels/panels.h"

#include <algorithm>
#include <cmath>
#include <format>

#include "session/views.h"

namespace tickrt::gui {

void drawTimelinePanel(const SimSession& session) {
  auto* state = ImGui::GetStateStorage();
  const auto follow_id = ImGui::GetID("Follow");
  bool follow = state->GetBool(follow_id, true);
  if (ImGui::Checkbox("Follow", &follow)) state->SetBool(follow_id, follow);
  const auto cycle = session.machine().cycle();
  const auto dma_count = session.machine().devices().front().config().num_copy_engines;
  const auto lanes = buildTimeline(session.machine().trace(), cycle, dma_count);
  const double now = static_cast<double>(cycle);
  const double fit = std::max(64.0, now * 1.08);
  const auto zoom_id = ImGui::GetID("Zoom");
  const auto span_id = ImGui::GetID("Span");
  const auto start_id = ImGui::GetID("Start");
  float zoom = state->GetFloat(zoom_id, 1);
  double span = follow ? std::max(1.0, fit * zoom) : state->GetFloat(span_id, fit);
  double start = state->GetFloat(start_id);
  const auto origin = ImGui::GetCursorScreenPos();
  const float em = ImGui::GetFontSize();
  const float row = em * 1.45f;
  const float left = origin.x + 7.5f * em;
  const float width = std::max(ImGui::GetContentRegionAvail().x - (left - origin.x), 4 * em);
  const float top = origin.y + row;
  const float bottom = top + row * lanes.size();
  const auto mouse = ImGui::GetMousePos();
  ImGui::InvisibleButton("##time axis", {left + width - origin.x, bottom - origin.y});
  if (ImGui::SetItemKeyOwner(ImGuiKey_MouseWheelY) && mouse.x >= left) {
    const float wheel = ImGui::GetIO().MouseWheel;
    if (wheel) {
      const double next = std::clamp(span * std::pow(0.8, wheel), 1.0, std::max(span, fit * 4));
      if (!follow) start = std::max(0.0, start + (span - next) * (mouse.x - left) / width);
      span = next;
      zoom = static_cast<float>(span / fit);
      state->SetFloat(zoom_id, zoom);
    }
  }
  if (follow) start = std::max(0.0, now - span * 0.94);
  state->SetFloat(start_id, static_cast<float>(start));
  state->SetFloat(span_id, static_cast<float>(span));
  auto x = [&](double t) { return left + static_cast<float>((t - start) / span) * width; };
  auto* draw = ImGui::GetWindowDrawList();
  const ImU32 ink = ImGui::GetColorU32(ImGuiCol_Text);
  draw->AddText({origin.x, origin.y}, ImGui::GetColorU32(ImGuiCol_TextDisabled), "Cycles");
  for (int tick = 0; tick <= 4; ++tick) {
    const double t = start + span * tick / 4;
    const auto label = std::format("{:.0f}", t);
    const float label_x = std::min(x(t), left + width - ImGui::CalcTextSize(label.c_str()).x);
    draw->AddText({label_x, origin.y}, ink, label.c_str());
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
