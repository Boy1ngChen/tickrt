#pragma once

#include <imgui.h>

namespace tickrt::gui {

struct Fonts {
  ImFont* ui = nullptr;
  ImFont* mono = nullptr;
};

// Loads the UI and monospace fonts from the macOS system font directory and merges a CJK font
// into both. Missing fonts are reported on stderr; a font that cannot be found falls back to
// ImGui's built-in default font.
Fonts loadFonts(ImGuiIO& io, float ui_size = 16.f, float mono_size = 15.f);

}  // namespace tickrt::gui
