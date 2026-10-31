#include "gui/fonts.h"

#include <cstdio>

namespace tickrt::gui {
namespace {

constexpr const char* kUiFontPaths[] = {"/System/Library/Fonts/SFNS.ttf",
                                        "/System/Library/Fonts/Helvetica.ttc"};
constexpr const char* kMonoFontPaths[] = {"/System/Library/Fonts/Menlo.ttc"};
constexpr const char* kCjkFontPath = "/System/Library/Fonts/Hiragino Sans GB.ttc";

// Adds the first font in paths that loads; falls back to ImGui's default font otherwise.
template <size_t N>
ImFont* addFirstAvailable(ImGuiIO& io, const char* const (&paths)[N], float size, const char* role) {
  ImFontConfig cfg;
  cfg.Flags |= ImFontFlags_NoLoadError;  // a missing file returns nullptr instead of asserting
  for (const char* path : paths) {
    if (ImFont* font = io.Fonts->AddFontFromFileTTF(path, size, &cfg)) return font;
  }
  std::fprintf(stderr, "warning: no %s font found; using the ImGui default font\n", role);
  ImFontConfig fallback;
  fallback.SizePixels = size;
  return io.Fonts->AddFontDefault(&fallback);
}

// Merges the CJK font into font so Chinese text typed into scripts renders as characters.
void mergeCjk(ImGuiIO& io, ImFont* font, float size) {
  ImFontConfig cfg;
  cfg.MergeMode = true;
  cfg.DstFont = font;
  cfg.Flags |= ImFontFlags_NoLoadError;
  if (io.Fonts->AddFontFromFileTTF(kCjkFontPath, size, &cfg) == nullptr) {
    std::fprintf(stderr, "warning: CJK font not found: %s\n", kCjkFontPath);
  }
}

}  // namespace

Fonts loadFonts(ImGuiIO& io, float ui_size, float mono_size) {
  Fonts fonts;
  fonts.ui = addFirstAvailable(io, kUiFontPaths, ui_size, "UI");
  mergeCjk(io, fonts.ui, ui_size);
  fonts.mono = addFirstAvailable(io, kMonoFontPaths, mono_size, "monospace");
  mergeCjk(io, fonts.mono, mono_size);
  io.FontDefault = fonts.ui;
  return fonts;
}

}  // namespace tickrt::gui
